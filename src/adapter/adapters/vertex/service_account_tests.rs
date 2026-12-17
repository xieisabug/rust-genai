use super::*;
use aws_lc_rs::{
	encoding::{AsDer, Pkcs8V1Der},
	rsa::KeySize,
	signature::{KeyPair, RSA_PKCS1_2048_8192_SHA256, UnparsedPublicKey},
};
use tokio::io::AsyncWriteExt;

async fn read_request(socket: &mut tokio::net::TcpStream) -> String {
	use tokio::io::AsyncReadExt;
	let mut bytes = Vec::new();
	let mut chunk = [0; 4096];
	loop {
		let n = socket.read(&mut chunk).await.unwrap();
		assert!(n > 0);
		bytes.extend_from_slice(&chunk[..n]);
		if let Some(end) = bytes.windows(4).position(|w| w == b"\r\n\r\n") {
			let headers = String::from_utf8_lossy(&bytes[..end]).to_ascii_lowercase();
			let length: usize = headers
				.lines()
				.find_map(|line| line.strip_prefix("content-length: "))
				.map(|v| v.parse().unwrap())
				.unwrap_or(0);
			if bytes.len() >= end + 4 + length {
				break;
			}
		}
	}
	String::from_utf8(bytes).unwrap()
}

#[tokio::test]
async fn test_vertex_service_account_signature_and_token_refresh() {
	let key = RsaKeyPair::generate(KeySize::Rsa2048).unwrap();
	let der: Pkcs8V1Der<'_> = key.as_der().unwrap();
	let mut json = serde_json::json!({
		"type":"service_account", "client_email":"fixture@project.iam.gserviceaccount.com",
		"private_key_id":"fixture", "token_uri":TOKEN_URL,
		"private_key":format!("-----BEGIN PRIVATE KEY-----\n{}\n-----END PRIVATE KEY-----\n", STANDARD.encode(der.as_ref()))
	});
	let base = "https://aiplatform.googleapis.com/v1/projects/demo/locations/global/";
	let account = ServiceAccount::parse(&json.to_string(), base, None).unwrap();
	let second = ServiceAccount::parse(&json.to_string(), base, None).unwrap();
	assert!(Arc::ptr_eq(&account.slot, &second.slot));
	let auth = crate::adapter::vertex::VertexAuth::new(
		crate::adapter::vertex::VertexAuthMode::ServiceAccount,
		base,
		&json.to_string(),
		None,
	)
	.unwrap();
	let client = crate::Client::builder()
		.with_service_target_resolver(auth.resolver())
		.build()
		.unwrap();
	assert!(
		!client
			.all_models(crate::adapter::AdapterKind::Vertex, ())
			.await
			.unwrap()
			.is_empty()
	);
	assert!(auth.target("gemini-test/../other").await.is_err());
	json["token_uri"] = "https://example.org/token".into();
	assert!(ServiceAccount::parse(&json.to_string(), base, None).is_err());

	let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
	let url = format!("http://{}/token", listener.local_addr().unwrap());
	let server = tokio::spawn(async move {
		for (status, body) in [
			(
				"200 OK",
				r#"{"access_token":"first","token_type":"Bearer","expires_in":3600}"#,
			),
			(
				"200 OK",
				r#"{"access_token":"second","token_type":"Bearer","expires_in":30}"#,
			),
			(
				"400 Bad Request",
				r#"{"error":"invalid_grant","error_description":"do-not-echo"}"#,
			),
		] {
			let (mut socket, _) = listener.accept().await.unwrap();
			let raw = read_request(&mut socket).await;
			let request = raw.split_once("\r\n\r\n").unwrap().1;
			let (grant, jwt) = request.split_once("&assertion=").unwrap();
			assert!(grant.ends_with("jwt-bearer"));
			let (input, signature) = jwt.rsplit_once('.').unwrap();
			UnparsedPublicKey::new(&RSA_PKCS1_2048_8192_SHA256, key.public_key().as_ref())
				.verify(input.as_bytes(), &URL_SAFE_NO_PAD.decode(signature).unwrap())
				.unwrap();
			let (header, claims) = input.split_once('.').unwrap();
			let decode = |part: &str| {
				serde_json::from_slice::<serde_json::Value>(&URL_SAFE_NO_PAD.decode(part).unwrap()).unwrap()
			};
			assert_eq!(decode(header)["alg"], "RS256");
			let claims = decode(claims);
			assert_eq!(claims["iss"], "fixture@project.iam.gserviceaccount.com");
			assert_eq!(claims["aud"], TOKEN_URL);
			assert_eq!(claims["scope"], SCOPE);
			assert_eq!(claims["exp"].as_i64().unwrap() - claims["iat"].as_i64().unwrap(), 3600);
			socket
				.write_all(
					format!(
						"HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
						body.len()
					)
					.as_bytes(),
				)
				.await
				.unwrap();
		}
	});
	let (a, b) = tokio::join!(account.exchange(&url), second.exchange(&url));
	assert_eq!(a.unwrap(), "first");
	assert_eq!(b.unwrap(), "first");
	let target = client.resolve_service_target("vertex::claude-sonnet-4-6").await.unwrap();
	assert_eq!(target.endpoint.base_url(), base);
	assert_eq!(target.auth.single_key_value().unwrap(), "first");
	account.slot.lock().await.as_mut().unwrap().refresh_at = Instant::now();
	assert_eq!(account.exchange(&url).await.unwrap(), "second");
	let error = account.exchange(&url).await.unwrap_err();
	assert!(error.contains("invalid_grant") && !error.contains("do-not-echo"));
	server.await.unwrap();
}
