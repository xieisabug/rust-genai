# Vertex AI authentication

Use `genai::adapter::vertex::VertexAuth` to bind a credential to a Google endpoint. Select the credential type explicitly. The existing Vertex adapter also accepts OAuth access tokens through a custom auth resolver.

```rust,no_run
use genai::adapter::vertex::{VertexAuth, VertexAuthMode, EXPRESS};
use genai::chat::ChatRequest;
use genai::Client;

# async fn example() -> Result<(), Box<dyn std::error::Error>> {
let key = std::env::var("VERTEX_EXPRESS_KEY")?;
let auth = VertexAuth::new(VertexAuthMode::ApiKey, EXPRESS, &key, None)?;
let client = Client::builder().with_service_target_resolver(auth.resolver()).build()?;
let response = client.exec_chat("vertex::gemini-3.8-flash", ChatRequest::from_user("Hi"), None).await?;
# Ok(())
# }
```

| Mode | Credential | Endpoint | Models |
| --- | --- | --- | --- |
| `ApiKey` | Vertex Express API key | `EXPRESS` | Gemini |
| `Oauth` | Raw OAuth access token without the Bearer prefix | Project URL | Gemini and Claude |
| `ServiceAccount` | Service account JSON contents | Project URL | Gemini and Claude |

Project URLs use either `https://aiplatform.googleapis.com/v1/projects/PROJECT/locations/global/` or `https://REGION-aiplatform.googleapis.com/v1/projects/PROJECT/locations/REGION/`. Availability depends on the Google Cloud project and location.

For service accounts the library signs a JWT locally, exchanges it at Google's OAuth token endpoint, and reuses the short-lived access token until one minute before expiry. The last argument to `VertexAuth::new` is an optional proxy URL for token exchange. Configure inference traffic with `WebConfig`. With manual OAuth, replace the credential when the caller's token expires.

Use the resolver on a dedicated client. With a shared client that has no service target resolver, call `auth.target(model).await` for each inference and pass that target to `exec_chat` or `exec_chat_stream`. Pass `auth.catalog()` to `all_models(AdapterKind::Vertex, ...)` for static candidates without requesting a token. Listing models does not test access.

[Express mode](https://docs.cloud.google.com/gemini/platform/models/start/express-mode) · [Google service account credentials](https://developers.google.com/identity/protocols/oauth2/service-account)
