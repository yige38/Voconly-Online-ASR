//! 云端 ASR 命令：测试连接 / 获取模型列表

use std::time::Instant;

use serde::Serialize;

use crate::backends::cloud_asr::{AuthProbe, CloudAsrBackend};
use crate::backends::{SpeechBackend, TranscribeParams};
use crate::config::CloudAsrConfig;

/// 测试连接结果
#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct TestCloudAsrResult {
    /// 是否通过（凭据有效即视为通过，静音被拒时附带说明）
    pub ok: bool,
    /// 展示给用户的消息
    pub message: String,
    /// 实际生效的请求方式（auto 探测结果）
    pub style: Option<String>,
    /// 耗时（毫秒）
    pub elapsed_ms: u64,
}

/// 测试云端 ASR 连接
///
/// 两段式：
/// 1. GET {base_url}/models 校验地址与 API Key（错 Key 明确报 401/403）
/// 2. 用 1 秒静音发起一次真实 ASR 请求
///
/// 注意：部分服务端（如 Token Plan）会拒绝纯静音音频。
/// 若凭据校验通过但静音被拒，返回 ok=true 并附带说明，提示用实际录音验证。
#[tauri::command]
pub async fn test_cloud_asr(config: CloudAsrConfig) -> Result<TestCloudAsrResult, String> {
    if config.base_url.trim().is_empty() {
        return Err("base_url is empty".to_string());
    }
    if config.model.trim().is_empty() {
        return Err("model is empty".to_string());
    }

    tauri::async_runtime::spawn_blocking(move || {
        let start = Instant::now();
        let backend = CloudAsrBackend::new(config.clone()).map_err(|e| e.to_string())?;

        // 1. 鉴权探测
        let auth = backend.probe_auth();
        if let AuthProbe::Rejected(msg) = &auth {
            return Err(msg.clone());
        }

        // 2. 真实 ASR 请求（1 秒静音）
        let silence = vec![0.0f32; 16000];
        let params = TranscribeParams::default();
        let elapsed = start.elapsed().as_millis() as u64;
        match backend.transcribe(&silence, &params) {
            Ok(_) => Ok(TestCloudAsrResult {
                ok: true,
                message: "Connection OK".to_string(),
                style: backend.detected_style_name(),
                elapsed_ms: elapsed,
            }),
            Err(e) => match auth {
                AuthProbe::Ok => Ok(TestCloudAsrResult {
                    ok: true,
                    message: format!(
                        "Credentials verified, but the server rejected the silent test audio: {}. Try a real recording to verify.",
                        e
                    ),
                    style: backend.detected_style_name(),
                    elapsed_ms: elapsed,
                }),
                _ => Err(e.to_string()),
            },
        }
    })
    .await
    .map_err(|e| format!("Test task failed: {}", e))?
}

/// 获取云端 ASR 模型列表（GET {base_url}/models）
#[tauri::command]
pub async fn list_cloud_asr_models(config: CloudAsrConfig) -> Result<Vec<String>, String> {
    if config.base_url.trim().is_empty() {
        return Err("base_url is empty".to_string());
    }
    tauri::async_runtime::spawn_blocking(move || {
        let backend = CloudAsrBackend::new(config).map_err(|e| e.to_string())?;
        backend.list_models().map_err(|e| e.to_string())
    })
    .await
    .map_err(|e| format!("List models task failed: {}", e))?
}
