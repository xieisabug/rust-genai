use aws_lc_rs::digest::{Context, SHA256};
use aws_lc_rs::{
	rand::SystemRandom,
	signature::{RSA_PKCS1_SHA256, RsaKeyPair},
};
use base64::{
	Engine,
	engine::general_purpose::{STANDARD, URL_SAFE_NO_PAD},
};
use serde::Deserialize;
use std::{
	collections::HashMap,
	sync::{Arc, LazyLock},
	time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};
use tokio::sync::Mutex;

const TOKEN_URL: &str = "https://oauth2.googleapis.com/token";
const SCOPE: &str = "https://www.googleapis.com/auth/cloud-platform";

#[derive(Deserialize)]
struct Credentials {
	#[serde(rename = "type")]
	kind: String,
	client_email: String,
	private_key: String,
	private_key_id: Option<String>,
	token_uri: Option<String>,
}

struct Token {
	value: String,
	refresh_at: Instant,
}

type Slot = Arc<Mutex<Option<Token>>>;
// Applications may construct a fresh client for every turn. Share only the short-lived token
// for the same document, destination and proxy. Never retain a private key in this table.
static TOKENS: LazyLock<std::sync::Mutex<HashMap<[u8; 32], Slot>>> = LazyLock::new(Default::default);

fn token_slot(json: &str, endpoint: &str, proxy: Option<&str>) -> Result<Slot, String> {
	let mut hash = Context::new(&SHA256);
	for part in [json, endpoint, proxy.unwrap_or_default()] {
		hash.update(&part.len().to_be_bytes());
		hash.update(part.as_bytes());
	}
	let id: [u8; 32] = hash.finish().as_ref().try_into().expect("SHA-256 digest");
	let mut tokens = TOKENS.lock().map_err(|_| "Vertex token cache is unavailable")?;
	tokens.retain(|_, slot| {
		Arc::strong_count(slot) > 1
			|| slot.try_lock().map_or(true, |entry| {
				entry.as_ref().is_some_and(|token| token.refresh_at > Instant::now())
			})
	});
	Ok(tokens.entry(id).or_default().clone())
}

pub(super) struct ServiceAccount {
	email: String,
	kid: Option<String>,
	key: RsaKeyPair,
	slot: Slot,
	proxy: Option<String>,
}

impl ServiceAccount {
	pub(super) fn parse(json: &str, endpoint: &str, proxy: Option<&str>) -> Result<Self, String> {
		let credentials: Credentials = serde_json::from_str(json)
			.map_err(|_| "Invalid Google service account JSON: check type, client_email and private_key")?;
		if credentials.kind != "service_account" || !credentials.client_email.ends_with(".gserviceaccount.com") {
			return Err("Expected a Google Cloud service account key".into());
		}
		if credentials.token_uri.as_deref().is_some_and(|url| url != TOKEN_URL) {
			return Err("Unexpected Google OAuth token_uri".into());
		}
		let pem = credentials
			.private_key
			.trim()
			.strip_prefix("-----BEGIN PRIVATE KEY-----")
			.and_then(|v| v.strip_suffix("-----END PRIVATE KEY-----"))
			.ok_or("Expected a PKCS#8 PEM private key")?;
		let der = STANDARD
			.decode(pem.split_ascii_whitespace().collect::<String>())
			.map_err(|_| "Invalid base64 in service account private key")?;
		let key = RsaKeyPair::from_pkcs8(&der).map_err(|_| "Invalid RSA service account private key")?;
		let slot = token_slot(json, endpoint, proxy)?;
		Ok(Self {
			email: credentials.client_email,
			kid: credentials.private_key_id,
			key,
			slot,
			proxy: proxy.map(str::to_owned),
		})
	}

	fn assertion(&self, now: i64) -> Result<String, String> {
		let mut header = serde_json::json!({"alg":"RS256","typ":"JWT"});
		if let Some(kid) = &self.kid {
			header["kid"] = kid.clone().into();
		}
		let claims = serde_json::json!({"iss":self.email,"scope":SCOPE,"aud":TOKEN_URL,"iat":now,"exp":now+3600});
		let input = format!(
			"{}.{}",
			URL_SAFE_NO_PAD.encode(header.to_string()),
			URL_SAFE_NO_PAD.encode(claims.to_string())
		);
		let mut signature = vec![0; self.key.public_modulus_len()];
		self.key
			.sign(
				&RSA_PKCS1_SHA256,
				&SystemRandom::new(),
				input.as_bytes(),
				&mut signature,
			)
			.map_err(|_| "Service account JWT signing failed")?;
		Ok(format!("{input}.{}", URL_SAFE_NO_PAD.encode(signature)))
	}

	pub(super) async fn token(&self) -> Result<String, String> {
		self.exchange(TOKEN_URL).await
	}

	async fn exchange(&self, url: &str) -> Result<String, String> {
		let mut cached = self.slot.lock().await;
		let now = Instant::now();
		if let Some(token) = cached.as_ref() {
			if now < token.refresh_at {
				return Ok(token.value.clone());
			}
		}
		let issued = SystemTime::now()
			.duration_since(UNIX_EPOCH)
			.map_err(|_| "Invalid system clock")?;
		let assertion = self.assertion(issued.as_secs() as i64)?;
		let mut builder = reqwest::Client::builder()
			.redirect(reqwest::redirect::Policy::none())
			.timeout(Duration::from_secs(15));
		if let Some(proxy) = self.proxy.as_deref().filter(|s| !s.trim().is_empty()) {
			builder = builder.proxy(reqwest::Proxy::all(proxy).map_err(|_| "Invalid proxy for Google OAuth")?);
		}
		let client = builder.build().map_err(|_| "Cannot build Google OAuth client")?;
		// Base64url JWT only contains unreserved form characters. Never relay a server's raw
		// error body: it could include the signed assertion, a bearer token or account details.
		let response = client
			.post(url)
			.header("Content-Type", "application/x-www-form-urlencoded")
			.body(format!(
				"grant_type=urn%3Aietf%3Aparams%3Aoauth%3Agrant-type%3Ajwt-bearer&assertion={assertion}"
			))
			.send()
			.await
			.map_err(|e| format!("Google OAuth token exchange failed: {}", e.without_url()))?;
		let status = response.status();
		if !status.is_success() {
			let error = response.json::<serde_json::Value>().await.ok();
			let reason = match error.as_ref().and_then(|e| e["error"].as_str()) {
				Some("invalid_grant") => "invalid_grant: check system time, service account and key status",
				Some("invalid_client") => "invalid_client: check service account status",
				Some("invalid_scope") => "invalid_scope: cloud-platform scope rejected",
				_ => "unrecognized OAuth error",
			};
			return Err(format!("Google OAuth token exchange failed (HTTP {status}): {reason}"));
		}
		#[derive(Deserialize)]
		struct Reply {
			access_token: String,
			expires_in: u64,
			token_type: String,
		}
		let reply: Reply = response.json().await.map_err(|_| "Invalid Google OAuth token response")?;
		if !reply.token_type.eq_ignore_ascii_case("bearer")
			|| reply.expires_in == 0
			|| reply.access_token.is_empty()
			|| !reply.access_token.bytes().all(|b| b.is_ascii_graphic())
		{
			return Err("Missing or invalid Google OAuth bearer token".into());
		}
		*cached = Some(Token {
			value: reply.access_token.clone(),
			refresh_at: now + Duration::from_secs(reply.expires_in.min(3600).saturating_sub(60)),
		});
		Ok(reply.access_token)
	}
}

#[cfg(test)]
#[path = "service_account_tests.rs"]
mod tests;
