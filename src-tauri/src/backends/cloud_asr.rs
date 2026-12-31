//! 云端 ASR 后端（OpenAI 兼容 / DashScope）
//!
//! 支持三种请求方式（`CloudAsrConfig.api_style`）：
//! - `transcriptions`: POST {base_url}/audio/transcriptions（multipart，标准 OpenAI）
//! - `chat_audio`:     POST {base_url}/chat/completions（input_audio + base64 WAV）
//! - `dashscope`:      POST {origin}/api/v1/services/aigc/multimodal-generation/generation
//!                     （DashScope 原生协议，部分网关如 Token Plan 仅支持此方式）
//! - `auto`:           依次探测 transcriptions → chat_audio → dashscope，
//!                     成功后缓存探测结果，后续请求直接走该方式。
//!
//! 线程模型：`SpeechBackend::transcribe()` 是同步方法，可能被 Tauri 的 async 命令
//! 在 tokio worker 线程上调用。因此异步请求始终在**独立的 std 线程**里通过
//! 本后端私有的 current_thread runtime `block_on` 驱动，
//! 绝不在 tokio worker 线程里直接 block_on（会 panic）。

use std::io;
use std::path::Path;
use std::sync::{Mutex, RwLock};
use std::time::Duration;

use super::{BackendType, SpeechBackend, TranscribeParams, TranscribeResult};
use crate::config::CloudAsrConfig;

/// 全局配置注入点（ModelManager 初始化时设置，云端路径访问时刷新）。
/// 供 trait 的静态 `load()` 使用；实际构造走 `CloudAsrBackend::new(cfg)`。
static CLOUD_CONFIG: RwLock<Option<CloudAsrConfig>> = RwLock::new(None);

/// 注入/刷新全局云端 ASR 配置
pub fn set_cloud_asr_config(cfg: CloudAsrConfig) {
    if let Ok(mut guard) = CLOUD_CONFIG.write() {
        *guard = Some(cfg);
    }
}

/// 请求方式
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ApiStyle {
    Transcriptions,
    ChatAudio,
    DashScope,
}

impl ApiStyle {
    fn from_config(s: &str) -> Option<Self> {
        match s {
            "transcriptions" => Some(Self::Transcriptions),
            "chat_audio" => Some(Self::ChatAudio),
            "dashscope" => Some(Self::DashScope),
            _ => None, // "auto" 或未知值 → 自动探测
        }
    }

    fn as_str(self) -> &'static str {
        match self {
            Self::Transcriptions => "transcriptions",
            Self::ChatAudio => "chat_audio",
            Self::DashScope => "dashscope",
        }
    }
}

/// 内部请求错误：区分 HTTP 状态错误与其他错误，供 auto 探测决策
enum RequestError {
    /// HTTP 非 2xx（携带状态码与脱敏后的响应体预览）
    Http { status: u16, body_preview: String },
    /// 网络/解析/配置等其他错误
    Other(String),
}

impl RequestError {
    fn into_io(self) -> io::Error {
        match self {
            Self::Http { status, body_preview } => io::Error::other(format!(
                "Cloud ASR request failed (HTTP {}): {}",
                status, body_preview
            )),
            Self::Other(msg) => io::Error::other(format!("Cloud ASR request failed: {}", msg)),
        }
    }

    /// auto 模式下是否应回退到下一种请求方式：
    /// 除 401/403 鉴权错误外（含连接错误/5xx），都继续探测下一种方式；
    /// 鉴权错误直接返回，不做无谓重试。
    fn should_fallback(&self) -> bool {
        match self {
            Self::Http { status, .. } => *status != 401 && *status != 403,
            Self::Other(_) => true,
        }
    }
}

/// 鉴权探测结果（GET {base_url}/models）
pub enum AuthProbe {
    /// 凭据有效
    Ok,
    /// 凭据被拒绝（401/403），携带错误信息
    Rejected(String),
    /// 无法判断（端点不存在/网络错误等）
    Unknown,
}

pub struct CloudAsrBackend {
    /// 私有 current_thread runtime，仅在独立线程中 block_on 驱动
    runtime: tokio::runtime::Runtime,
    /// HTTP 客户端（代理开关变化时重建）
    client: Mutex<reqwest::Client>,
    /// 当前配置（支持运行时热更新）
    config: Mutex<CloudAsrConfig>,
    /// auto 模式探测成功后的缓存
    detected_style: Mutex<Option<ApiStyle>>,
}

/// 构建 HTTP 客户端：use_system_proxy=false 时禁用代理（直连）
fn build_client(use_system_proxy: bool) -> io::Result<reqwest::Client> {
    let mut builder = reqwest::Client::builder().connect_timeout(Duration::from_secs(10));
    if !use_system_proxy {
        builder = builder.no_proxy();
    }
    builder
        .build()
        .map_err(|e| io::Error::other(format!("Failed to create HTTP client: {}", e)))
}

impl CloudAsrBackend {
    /// 用显式配置创建后端
    pub fn new(config: CloudAsrConfig) -> io::Result<Self> {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .map_err(|e| io::Error::other(format!("Failed to create cloud ASR runtime: {}", e)))?;
        let client = build_client(config.use_system_proxy)?;
        Ok(Self {
            runtime,
            client: Mutex::new(client),
            config: Mutex::new(config),
            detected_style: Mutex::new(None),
        })
    }

    /// 取当前 HTTP 客户端快照
    fn client(&self) -> reqwest::Client {
        self.client
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    /// 热更新配置；base_url/model 变化时清空 auto 探测缓存，代理开关变化时重建客户端
    pub fn update_config(&self, cfg: CloudAsrConfig) {
        if let Ok(mut guard) = self.config.lock() {
            if guard.base_url != cfg.base_url || guard.model != cfg.model {
                if let Ok(mut style) = self.detected_style.lock() {
                    *style = None;
                }
            }
            if guard.use_system_proxy != cfg.use_system_proxy {
                if let Ok(new_client) = build_client(cfg.use_system_proxy) {
                    if let Ok(mut client) = self.client.lock() {
                        *client = new_client;
                    }
                }
            }
            *guard = cfg;
        }
    }

    /// 当前生效的请求方式名称（用于测试连接结果展示）
    pub fn detected_style_name(&self) -> Option<String> {
        self.detected_style
            .lock()
            .ok()
            .and_then(|g| g.map(|s| s.as_str().to_string()))
    }

    /// 在独立线程中驱动私有 runtime（避免在 tokio worker 线程里 block_on）
    fn run_async<F, T>(&self, f: F) -> io::Result<T>
    where
        F: std::future::Future<Output = io::Result<T>> + Send,
        T: Send,
    {
        std::thread::scope(|scope| {
            scope
                .spawn(|| self.runtime.block_on(f))
                .join()
                .map_err(|_| io::Error::other("Cloud ASR worker thread panicked"))?
        })
    }

    /// 鉴权探测：GET {base_url}/models（轻量、不消耗 ASR 额度）
    pub fn probe_auth(&self) -> AuthProbe {
        let cfg = match self.config.lock() {
            Ok(g) => g.clone(),
            Err(_) => return AuthProbe::Unknown,
        };
        let url = format!("{}/models", cfg.base_url.trim_end_matches('/'));
        let client = self.client();
        let key = cfg.api_key.clone();
        let result = self.run_async(async move {
            let resp = client
                .get(&url)
                .bearer_auth(&key)
                .timeout(Duration::from_secs(15))
                .send()
                .await
                .map_err(|e| io::Error::other(e.to_string()))?;
            Ok(resp.status().as_u16())
        });
        match result {
            Ok(200..=299) => AuthProbe::Ok,
            Ok(status @ (401 | 403)) => AuthProbe::Rejected(format!(
                "API Key invalid or unauthorized (HTTP {})",
                status
            )),
            _ => AuthProbe::Unknown,
        }
    }

    /// 获取模型列表（GET {base_url}/models，解析 data[].id）
    pub fn list_models(&self) -> io::Result<Vec<String>> {
        let cfg = self
            .config
            .lock()
            .map_err(|_| io::Error::other("Cloud ASR config lock poisoned"))?
            .clone();
        if cfg.base_url.trim().is_empty() {
            return Err(io::Error::other("Cloud ASR base_url is empty"));
        }
        let url = format!("{}/models", cfg.base_url.trim_end_matches('/'));
        let client = self.client();
        let key = cfg.api_key.clone();
        self.run_async(async move {
            let resp = client
                .get(&url)
                .bearer_auth(&key)
                .timeout(Duration::from_secs(20))
                .send()
                .await
                .map_err(|e| io::Error::other(format!("Connection failed: {}", e)))?;
            let status = resp.status();
            let body = resp.text().await.unwrap_or_default();
            if !status.is_success() {
                return Err(io::Error::other(format!(
                    "Failed to list models (HTTP {}): {}",
                    status.as_u16(),
                    redact(&truncate_chars(&body, 300), &key)
                )));
            }
            let json: serde_json::Value = serde_json::from_str(&body)
                .map_err(|e| io::Error::other(format!("Invalid JSON from /models: {}", e)))?;
            let models = json["data"]
                .as_array()
                .map(|arr| {
                    arr.iter()
                        .filter_map(|m| m["id"].as_str().map(String::from))
                        .collect()
                })
                .unwrap_or_default();
            Ok(models)
        })
    }

    /// 异步转写主逻辑（在私有 runtime 上执行）
    async fn transcribe_async(
        &self,
        cfg: &CloudAsrConfig,
        wav: &[u8],
        language: Option<&str>,
    ) -> Result<String, RequestError> {
        let fixed = ApiStyle::from_config(&cfg.api_style);

        // 固定方式：直接请求
        if let Some(style) = fixed {
            return self.request_style(style, cfg, wav, language).await;
        }

        // auto：优先使用已缓存的探测结果
        let cached = self.detected_style.lock().ok().and_then(|g| *g);
        let mut order: Vec<ApiStyle> = vec![
            ApiStyle::Transcriptions,
            ApiStyle::ChatAudio,
            ApiStyle::DashScope,
        ];
        if let Some(c) = cached {
            order.retain(|s| *s != c);
            order.insert(0, c);
        }

        let mut last_err: Option<RequestError> = None;
        for style in order {
            match self.request_style(style, cfg, wav, language).await {
                Ok(text) => {
                    if let Ok(mut guard) = self.detected_style.lock() {
                        *guard = Some(style);
                    }
                    log::info!(
                        "[CloudASR] style={} succeeded, url={}",
                        style.as_str(),
                        sanitize_url(&cfg.base_url)
                    );
                    return Ok(text);
                }
                Err(e) => {
                    if !e.should_fallback() {
                        return Err(e);
                    }
                    log::info!(
                        "[CloudASR] style={} unavailable ({}), trying next style",
                        style.as_str(),
                        match &e {
                            RequestError::Http { status, .. } => format!("HTTP {}", status),
                            RequestError::Other(m) => m.clone(),
                        }
                    );
                    last_err = Some(e);
                }
            }
        }
        Err(last_err.unwrap_or_else(|| RequestError::Other("No API style available".to_string())))
    }

    /// 按指定方式发起一次请求
    async fn request_style(
        &self,
        style: ApiStyle,
        cfg: &CloudAsrConfig,
        wav: &[u8],
        language: Option<&str>,
    ) -> Result<String, RequestError> {
        let timeout = Duration::from_secs(cfg.timeout_secs.max(1));
        let base = cfg.base_url.trim_end_matches('/');
        let client = self.client();
        match style {
            ApiStyle::Transcriptions => {
                let url = format!("{}/audio/transcriptions", base);
                let part = reqwest::multipart::Part::bytes(wav.to_vec())
                    .file_name("audio.wav")
                    .mime_str("audio/wav")
                    .map_err(|e| RequestError::Other(e.to_string()))?;
                let mut form = reqwest::multipart::Form::new()
                    .part("file", part)
                    .text("model", cfg.model.clone());
                if let Some(lang) = language {
                    form = form.text("language", lang.to_string());
                }
                let resp = client
                    .post(&url)
                    .bearer_auth(&cfg.api_key)
                    .multipart(form)
                    .timeout(timeout)
                    .send()
                    .await
                    .map_err(|e| RequestError::Other(format!("Connection failed: {}", reqwest_err_chain(&e))))?;
                let (status, body) = Self::read_response(resp).await?;
                if !status.is_success() {
                    return Err(RequestError::Http {
                        status: status.as_u16(),
                        body_preview: redact(&truncate_chars(&body, 300), &cfg.api_key),
                    });
                }
                let json: serde_json::Value = serde_json::from_str(&body).map_err(|e| {
                    RequestError::Other(format!("Invalid JSON response: {}", e))
                })?;
                json["text"]
                    .as_str()
                    .map(|s| s.to_string())
                    .ok_or_else(|| RequestError::Other("Response missing 'text' field".to_string()))
            }
            ApiStyle::ChatAudio => {
                let url = format!("{}/chat/completions", base);
                let b64 = base64_encode(wav);
                let body = serde_json::json!({
                    "model": cfg.model,
                    "messages": [{
                        "role": "user",
                        "content": [
                            {"type": "input_audio", "input_audio": {"data": b64, "format": "wav"}},
                            {"type": "text", "text": "请把这段音频逐字转写成文字，只输出转写结果，不要解释。"}
                        ]
                    }]
                });
                let resp = client
                    .post(&url)
                    .bearer_auth(&cfg.api_key)
                    .json(&body)
                    .timeout(timeout)
                    .send()
                    .await
                    .map_err(|e| RequestError::Other(format!("Connection failed: {}", reqwest_err_chain(&e))))?;
                let (status, body_text) = Self::read_response(resp).await?;
                if !status.is_success() {
                    return Err(RequestError::Http {
                        status: status.as_u16(),
                        body_preview: redact(&truncate_chars(&body_text, 300), &cfg.api_key),
                    });
                }
                let json: serde_json::Value = serde_json::from_str(&body_text).map_err(|e| {
                    RequestError::Other(format!("Invalid JSON response: {}", e))
                })?;
                let content = &json["choices"][0]["message"]["content"];
                if let Some(s) = content.as_str() {
                    return Ok(s.to_string());
                }
                // 部分服务返回 content 数组（[{type:"text",text:...}]）
                if let Some(arr) = content.as_array() {
                    let text: String = arr
                        .iter()
                        .filter_map(|p| p["text"].as_str())
                        .collect::<Vec<_>>()
                        .join("");
                    return Ok(text);
                }
                Err(RequestError::Other(
                    "Response missing 'choices[0].message.content'".to_string(),
                ))
            }
            ApiStyle::DashScope => {
                // DashScope 原生端点位于 host 根路径，与 base_url 的 /compatible-mode/v1 无关
                let origin = url_origin(base).ok_or_else(|| {
                    RequestError::Other(format!("Invalid base_url: {}", sanitize_url(base)))
                })?;
                let url = format!(
                    "{}/api/v1/services/aigc/multimodal-generation/generation",
                    origin
                );
                let data_uri = format!("data:audio/wav;base64,{}", base64_encode(wav));
                let mut parameters = serde_json::json!({"format": "wav"});
                if let Some(lang) = language {
                    parameters["language_hints"] = serde_json::json!([lang]);
                }
                let body = serde_json::json!({
                    "model": cfg.model,
                    "input": {
                        "messages": [{
                            "role": "user",
                            "content": [{"type": "input_audio", "input_audio": {"data": data_uri}}]
                        }]
                    },
                    "parameters": parameters
                });
                let resp = client
                    .post(&url)
                    .bearer_auth(&cfg.api_key)
                    .json(&body)
                    .timeout(timeout)
                    .send()
                    .await
                    .map_err(|e| RequestError::Other(format!("Connection failed: {}", reqwest_err_chain(&e))))?;
                let (status, body_text) = Self::read_response(resp).await?;
                if !status.is_success() {
                    return Err(RequestError::Http {
                        status: status.as_u16(),
                        body_preview: redact(&truncate_chars(&body_text, 300), &cfg.api_key),
                    });
                }
                let json: serde_json::Value = serde_json::from_str(&body_text).map_err(|e| {
                    RequestError::Other(format!("Invalid JSON response: {}", e))
                })?;
                // 标准响应在 output.text；部分网关同时提供顶层 text
                if let Some(s) = json["output"]["text"].as_str() {
                    return Ok(s.to_string());
                }
                if let Some(s) = json["text"].as_str() {
                    return Ok(s.to_string());
                }
                Err(RequestError::Other(format!(
                    "Response missing 'output.text': {}",
                    redact(&truncate_chars(&body_text, 300), &cfg.api_key)
                )))
            }
        }
    }

    async fn read_response(
        resp: reqwest::Response,
    ) -> Result<(reqwest::StatusCode, String), RequestError> {
        let status = resp.status();
        let body = resp.text().await.unwrap_or_default();
        Ok((status, body))
    }
}

impl SpeechBackend for CloudAsrBackend {
    /// 忽略模型路径，配置通过全局注入点读取
    fn load(_model_path: &Path) -> io::Result<Self> {
        let cfg = CLOUD_CONFIG
            .read()
            .ok()
            .and_then(|g| g.clone())
            .ok_or_else(|| io::Error::other("Cloud ASR config not injected"))?;
        Self::new(cfg)
    }

    fn transcribe(
        &self,
        audio: &[f32],
        params: &TranscribeParams,
    ) -> io::Result<TranscribeResult> {
        let cfg = self
            .config
            .lock()
            .map_err(|_| io::Error::other("Cloud ASR config lock poisoned"))?
            .clone();
        if cfg.base_url.trim().is_empty() || cfg.model.trim().is_empty() {
            return Err(io::Error::other(
                "Cloud ASR not configured: base_url and model are required",
            ));
        }

        let wav = encode_wav_16k_mono(audio)?;
        let language = normalize_language(&params.language);
        let duration_ms = audio.len() / 16;
        log::info!(
            "[CloudASR] transcribe: model={}, style={}, audio={}ms, url={}",
            cfg.model,
            cfg.api_style,
            duration_ms,
            sanitize_url(&cfg.base_url)
        );

        let text = self.run_async(async {
            self.transcribe_async(&cfg, &wav, language.as_deref())
                .await
                .map_err(RequestError::into_io)
        })?;
        Ok(TranscribeResult::new(text.trim().to_string()))
    }

    fn memory_usage(&self) -> u64 {
        0
    }

    fn backend_type(&self) -> BackendType {
        BackendType::CloudOpenAi
    }

    fn supports_streaming(&self) -> bool {
        false
    }
}

/// 展开 reqwest 错误的原因链（其 Display 默认隐藏底层原因）
fn reqwest_err_chain(e: &reqwest::Error) -> String {
    let mut msg = e.to_string();
    let mut src: Option<&(dyn std::error::Error + 'static)> = std::error::Error::source(e);
    while let Some(s) = src {
        msg.push_str(": ");
        msg.push_str(&s.to_string());
        src = s.source();
    }
    msg
}

/// 语言归一化：空/"auto" → None（不传语言参数）
fn normalize_language(language: &str) -> Option<String> {
    let lang = language.trim();
    if lang.is_empty() || lang.eq_ignore_ascii_case("auto") {
        None
    } else {
        Some(lang.to_string())
    }
}

/// 把 &[f32]（16kHz 单声道）编码为 16-bit PCM WAV。
/// 使用已有依赖 hound，不引入新 crate。
fn encode_wav_16k_mono(audio: &[f32]) -> io::Result<Vec<u8>> {
    let spec = hound::WavSpec {
        channels: 1,
        sample_rate: 16000,
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };
    let mut cursor = std::io::Cursor::new(Vec::with_capacity(44 + audio.len() * 2));
    {
        let mut writer = hound::WavWriter::new(&mut cursor, spec).map_err(io::Error::other)?;
        for &sample in audio {
            let v = (sample.clamp(-1.0, 1.0) * 32767.0) as i16;
            writer.write_sample(v).map_err(io::Error::other)?;
        }
        writer.finalize().map_err(io::Error::other)?;
    }
    Ok(cursor.into_inner())
}

/// 标准 base64 编码（手写实现，避免引入新 crate）
fn base64_encode(data: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(data.len().div_ceil(3) * 4);
    for chunk in data.chunks(3) {
        let b0 = chunk[0] as u32;
        let b1 = chunk.get(1).copied().unwrap_or(0) as u32;
        let b2 = chunk.get(2).copied().unwrap_or(0) as u32;
        let n = (b0 << 16) | (b1 << 8) | b2;
        out.push(TABLE[(n >> 18) as usize & 63] as char);
        out.push(TABLE[(n >> 12) as usize & 63] as char);
        if chunk.len() > 1 {
            out.push(TABLE[(n >> 6) as usize & 63] as char);
        } else {
            out.push('=');
        }
        if chunk.len() > 2 {
            out.push(TABLE[n as usize & 63] as char);
        } else {
            out.push('=');
        }
    }
    out
}

/// 提取 URL 的 scheme://host[:port]（去掉路径），用于拼接 DashScope 原生端点
fn url_origin(base_url: &str) -> Option<String> {
    let url = reqwest::Url::parse(base_url).ok()?;
    let host = url.host_str()?;
    Some(match url.port() {
        Some(port) => format!("{}://{}:{}", url.scheme(), host, port),
        None => format!("{}://{}", url.scheme(), host),
    })
}

/// URL 脱敏：去掉 userinfo（user:pass@）与 query/fragment，仅保留 scheme://host/path
fn sanitize_url(base_url: &str) -> String {
    match reqwest::Url::parse(base_url) {
        Ok(mut url) => {
            let _ = url.set_username("");
            let _ = url.set_password(None);
            url.set_query(None);
            url.set_fragment(None);
            url.to_string()
        }
        Err(_) => "<invalid-url>".to_string(),
    }
}

/// 按字符安全截断（避免切断多字节 UTF-8）
fn truncate_chars(s: &str, max_chars: usize) -> String {
    s.chars().take(max_chars).collect()
}

/// 从文本中抹掉 API Key（防止服务端回显等极端情况泄露密钥）
fn redact(s: &str, api_key: &str) -> String {
    if api_key.is_empty() {
        s.to_string()
    } else {
        s.replace(api_key, "***")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_base64_encode() {
        assert_eq!(base64_encode(b""), "");
        assert_eq!(base64_encode(b"f"), "Zg==");
        assert_eq!(base64_encode(b"fo"), "Zm8=");
        assert_eq!(base64_encode(b"foo"), "Zm9v");
        assert_eq!(base64_encode(b"foobar"), "Zm9vYmFy");
    }

    #[test]
    fn test_wav_header() {
        let wav = encode_wav_16k_mono(&[0.0; 16000]).unwrap();
        assert_eq!(wav.len(), 44 + 32000);
        assert_eq!(&wav[0..4], b"RIFF");
        assert_eq!(&wav[8..12], b"WAVE");
    }

    #[test]
    fn test_url_origin() {
        assert_eq!(
            url_origin("https://token-plan.maas.qianwenaiapi.com/compatible-mode/v1").unwrap(),
            "https://token-plan.maas.qianwenaiapi.com"
        );
        assert_eq!(
            url_origin("http://localhost:8080/v1").unwrap(),
            "http://localhost:8080"
        );
    }

    #[test]
    fn test_sanitize_url() {
        assert_eq!(
            sanitize_url("https://user:secret@example.com/v1?key=abc"),
            "https://example.com/v1"
        );
    }

    #[test]
    fn test_redact() {
        assert_eq!(redact("error: sk-abc123 invalid", "sk-abc123"), "error: *** invalid");
    }
}
