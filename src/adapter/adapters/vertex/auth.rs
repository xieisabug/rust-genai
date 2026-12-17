use super::service_account::ServiceAccount;
use crate::adapter::AdapterKind;
use crate::resolver::Result as ResolverResult;
use crate::resolver::{AuthData, Endpoint, ProviderConfig, ServiceTargetResolver};
use crate::{ModelIden, ModelSpec, ServiceTarget};
use futures::future::BoxFuture;
use std::sync::{Arc, LazyLock};

/// Express includes the Google publisher in the base URL and requires an API key.
pub const EXPRESS: &str = "https://aiplatform.googleapis.com/v1/publishers/google/";

/// Validate the destination before accepting credentials. No environment fallback.
pub fn normalize_endpoint(raw: &str) -> Result<String, String> {
	static PROJECT: LazyLock<regex::Regex> = LazyLock::new(|| {
		regex::Regex::new(r"^https://(?:([a-z0-9-]+)-)?aiplatform\.googleapis\.com/v1/projects/[a-z0-9][a-z0-9-]*/locations/([a-z0-9][a-z0-9-]*)$").unwrap()
	});
	let base = raw.trim().strip_suffix('/').unwrap_or(raw.trim());
	if base == EXPRESS.trim_end_matches('/') {
		return Ok(EXPRESS.into());
	}
	let valid = PROJECT.captures(base).is_some_and(|parts| {
		let location = &parts[2];
		let region = parts.get(1).map(|m| m.as_str());
		if location == "global" {
			region.is_none()
		} else {
			region == Some(location)
		}
	});
	if !valid {
		return Err("Vertex AI requires a Google Cloud project and a matching location endpoint".into());
	}
	Ok(format!("{base}/"))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Deserialize, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum VertexAuthMode {
	Oauth,
	ApiKey,
	ServiceAccount,
}

impl VertexAuthMode {
	pub fn name(self) -> &'static str {
		match self {
			Self::Oauth => "oauth",
			Self::ApiKey => "api_key",
			Self::ServiceAccount => "service_account",
		}
	}

	pub fn endpoint(self, raw: &str) -> Result<String, String> {
		let endpoint = normalize_endpoint(raw)?;
		if (self == Self::ApiKey) != (endpoint == EXPRESS) {
			return Err("Vertex authentication mode does not match the endpoint".into());
		}
		Ok(endpoint)
	}

	pub fn check_model(self, code: &str) -> Result<(), String> {
		if !(code.starts_with("gemini-") || code.starts_with("claude-"))
			|| code.len() <= 7
			|| !code.bytes().all(|b| b.is_ascii_alphanumeric() || b"-_.@".contains(&b))
		{
			return Err("Expected a Vertex model ID starting with gemini- or claude-".into());
		}
		if self == Self::ApiKey && !code.starts_with("gemini-") {
			return Err(
				"Vertex Express API keys only support Gemini. Use OAuth or a service account for Claude.".into(),
			);
		}
		Ok(())
	}
}

enum Credential {
	Static(AuthData),
	Signer(ServiceAccount),
}

/// A reusable credential bound to a validated Vertex endpoint. Clones share the signer.
/// Use resolver() on a dedicated client, or target() once per call on a shared client.
#[derive(Clone)]
pub struct VertexAuth {
	mode: VertexAuthMode,
	endpoint: Endpoint,
	credential: Arc<Credential>,
}

impl VertexAuth {
	/// For service accounts, pass the JSON document, not a file name. The optional
	/// proxy is used for token exchange only. Configure inference via WebConfig.
	pub fn new(mode: VertexAuthMode, endpoint: &str, credential: &str, proxy: Option<&str>) -> Result<Self, String> {
		let base = mode.endpoint(endpoint)?;
		let credential = match mode {
			VertexAuthMode::ServiceAccount => Credential::Signer(ServiceAccount::parse(credential, &base, proxy)?),
			VertexAuthMode::Oauth | VertexAuthMode::ApiKey => {
				if credential.is_empty()
					|| credential.starts_with('{')
					|| !credential.bytes().all(|b| b.is_ascii_graphic())
				{
					return Err("Expected a raw Vertex API key or OAuth access token without a Bearer prefix".into());
				}
				Credential::Static(AuthData::from_single(credential))
			}
		};
		Ok(Self {
			mode,
			endpoint: Endpoint::from_owned(base),
			credential: Arc::new(credential),
		})
	}

	/// Resolve against the configured endpoint only, never a caller-supplied target.
	pub async fn target(&self, model: impl Into<ModelSpec>) -> Result<ServiceTarget, String> {
		let name = match model.into() {
			ModelSpec::Name(name) => name,
			ModelSpec::Iden(model) => model.model_name,
			ModelSpec::Target(target) => target.model.model_name,
		};
		let (namespace, code) = name.namespace_and_name();
		if namespace.is_some_and(|ns| ns != "vertex") {
			return Err("Expected a Vertex model namespace".into());
		}
		self.mode.check_model(code)?;
		let auth = match self.credential.as_ref() {
			Credential::Static(auth) => auth.clone(),
			Credential::Signer(signer) => AuthData::from_single(signer.token().await?),
		};
		Ok(ServiceTarget {
			endpoint: self.endpoint.clone(),
			auth,
			model: ModelIden::new(AdapterKind::Vertex, name),
		})
	}

	/// The Vertex model list is static and never needs a token exchange.
	pub fn catalog(&self) -> ProviderConfig {
		ProviderConfig::from_endpoint(self.endpoint.clone()).with_auth(AuthData::None)
	}

	pub fn resolver(&self) -> ServiceTargetResolver {
		let auth = self.clone();
		ServiceTargetResolver::from_resolver_async_fn(
			move |target: ServiceTarget| -> BoxFuture<'static, ResolverResult<ServiceTarget>> {
				let auth = auth.clone();
				Box::pin(async move {
					if target.model.model_name.as_str().is_empty() {
						return Ok(ServiceTarget {
							endpoint: auth.endpoint,
							auth: AuthData::None,
							model: target.model,
						});
					}
					auth.target(target.model).await.map_err(crate::resolver::Error::Custom)
				})
			},
		)
	}
}
