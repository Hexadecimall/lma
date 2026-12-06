//! Public, dependency-free chat shell. API authentication remains in `server`.
//!
//! Mount `index` at `/`, `script` at `/chat.js`, and `style` at `/style.css`
//! outside the API authorization middleware.

use axum::{
    Router,
    extract::Request,
    http::{HeaderValue, Method, StatusCode, Uri, header, uri::Authority},
    middleware::{self, Next},
    response::{Html, IntoResponse, Response},
};

pub(super) fn editor_access(router: Router, host: &str) -> Result<Router, String> {
    let Some(origin) = std::env::var_os("LMA_ZED_ORIGIN") else {
        return Ok(router);
    };
    let origin = origin.to_str().ok_or("LMA_ZED_ORIGIN must be a URL origin")?;
    if !matches!(host, "localhost" | "127.0.0.1" | "::1") {
        return Err("LMA_ZED_ORIGIN requires a loopback server address".into());
    }
    let url: Uri = origin.parse().map_err(|_| "LMA_ZED_ORIGIN must be a URL origin")?;
    let site = match (url.scheme_str(), url.authority()) {
        (Some(scheme), Some(authority)) => format!("{scheme}://{authority}"),
        _ => return Err("LMA_ZED_ORIGIN must be a URL origin".into()),
    };
    if site != origin
        || !matches!(url.scheme_str(), Some("https") | Some("http"))
        || (url.scheme_str() == Some("http")
            && !matches!(url.host(), Some("localhost" | "127.0.0.1" | "[::1]")))
        || url.authority().is_some_and(|part| part.as_str().contains('@'))
    {
        return Err("LMA_ZED_ORIGIN must use HTTPS or loopback HTTP, with no path".into());
    }
    let origin = HeaderValue::from_str(origin).map_err(|_| "Invalid LMA_ZED_ORIGIN")?;
    Ok(editor_routes(router, origin))
}

fn editor_routes(router: Router, origin: HeaderValue) -> Router {
    router.layer(middleware::from_fn(move |request: Request, next: Next| {
        let origin = origin.clone();
        async move {
            let Some(request_origin) = request.headers().get(header::ORIGIN) else {
                return next.run(request).await;
            };
            let same_origin = request.headers().get(header::HOST)
                .and_then(|host| host.to_str().ok())
                .and_then(|host| host.parse::<Authority>().ok())
                .is_some_and(|host| {
                    matches!(host.host(), "localhost" | "127.0.0.1" | "[::1]")
                        && request_origin.as_bytes() == format!("http://{host}").as_bytes()
                });
            if same_origin {
                return next.run(request).await;
            }
            if request_origin != origin {
                return StatusCode::FORBIDDEN.into_response();
            }
            let expected = match request.uri().path() {
                "/v1/models" => "GET",
                "/v1/chat/completions" => "POST",
                _ => return StatusCode::FORBIDDEN.into_response(),
            };
            let preflight = request.method() == Method::OPTIONS;
            let allow_private = preflight
                && request.headers().get("access-control-request-private-network")
                    .is_some_and(|value| value == "true");
            let mut response = if preflight {
                if request.headers().get(header::ACCESS_CONTROL_REQUEST_METHOD)
                    .is_none_or(|method| method != expected)
                {
                    return StatusCode::METHOD_NOT_ALLOWED.into_response();
                }
                StatusCode::NO_CONTENT.into_response()
            } else {
                if request.method().as_str() != expected {
                    return StatusCode::METHOD_NOT_ALLOWED.into_response();
                }
                next.run(request).await
            };
            let headers = response.headers_mut();
            headers.insert(header::ACCESS_CONTROL_ALLOW_ORIGIN, origin);
            headers.append(header::VARY, HeaderValue::from_static("Origin"));
            if preflight {
                headers.insert(header::ACCESS_CONTROL_ALLOW_METHODS, HeaderValue::from_static(expected));
                headers.insert(header::ACCESS_CONTROL_ALLOW_HEADERS, HeaderValue::from_static("Authorization, Content-Type"));
                if allow_private {
                    headers.insert("access-control-allow-private-network", HeaderValue::from_static("true"));
                }
            }
            response
        }
    }))
}

const CSP: &str = "default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' data: blob:; connect-src 'self'; object-src 'none'; base-uri 'none'; frame-ancestors 'none'; form-action 'self'";
const INDEX: &str = include_str!("ui/index.html");
const SCRIPT: &str = include_str!("ui/chat.js");
const STYLE: &str = include_str!("ui/style.css");

fn secure(mut response: Response) -> Response {
    let headers = response.headers_mut();
    headers.insert(
        header::CONTENT_SECURITY_POLICY,
        HeaderValue::from_static(CSP),
    );
    headers.insert(
        header::X_CONTENT_TYPE_OPTIONS,
        HeaderValue::from_static("nosniff"),
    );
    headers.insert(
        header::REFERRER_POLICY,
        HeaderValue::from_static("no-referrer"),
    );
    // The assets are embedded in the executable, with no fingerprinted URLs.
    headers.insert(header::CACHE_CONTROL, HeaderValue::from_static("no-store"));
    response
}

pub(super) async fn index() -> impl IntoResponse {
    secure(Html(INDEX).into_response())
}

pub(super) async fn script() -> impl IntoResponse {
    secure(
        (
            [(header::CONTENT_TYPE, "text/javascript; charset=utf-8")],
            SCRIPT,
        )
            .into_response(),
    )
}

pub(super) async fn style() -> impl IntoResponse {
    secure(([(header::CONTENT_TYPE, "text/css; charset=utf-8")], STYLE).into_response())
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::{
        Router,
        body::Body,
        http::{Request, StatusCode},
        routing::get,
    };
    use http_body_util::BodyExt;
    use tower::ServiceExt;

    fn app() -> Router {
        Router::new()
            .route("/", get(index))
            .route("/chat.js", get(script))
            .route("/style.css", get(style))
    }

    #[tokio::test]
    async fn editor_access_is_limited_to_one_origin_and_inference_routes() {
        let allowed = "https://editor.example";
        let router = editor_routes(
            Router::new()
                .route("/v1/models", get(|| async { StatusCode::OK }))
                .route("/v1/chat/completions", axum::routing::post(|| async { StatusCode::UNAUTHORIZED }))
                .route("/api/delete", axum::routing::post(|| async { StatusCode::OK })),
            HeaderValue::from_static(allowed),
        );
        for (method, path, origin, status, cors) in [
            ("OPTIONS", "/v1/chat/completions", allowed, StatusCode::NO_CONTENT, true),
            ("POST", "/v1/chat/completions", allowed, StatusCode::UNAUTHORIZED, true),
            ("GET", "/v1/models", allowed, StatusCode::OK, true),
            ("GET", "/v1/models", "https://other.example", StatusCode::FORBIDDEN, false),
            ("POST", "/api/delete", allowed, StatusCode::FORBIDDEN, false),
            ("POST", "/api/delete", "http://127.0.0.1:8080", StatusCode::OK, false),
        ] {
            let response = router.clone().oneshot(Request::builder()
                .method(method).uri(path).header(header::ORIGIN, origin).header(header::HOST, "127.0.0.1:8080")
                .header(header::ACCESS_CONTROL_REQUEST_METHOD, "POST")
                .body(Body::empty()).unwrap()).await.unwrap();
            assert_eq!(response.status(), status);
            assert_eq!(response.headers().get(header::ACCESS_CONTROL_ALLOW_ORIGIN).is_some(), cors);
        }
    }

    #[tokio::test]
    async fn public_assets_have_exact_bodies_types_and_security_headers() {
        for (path, content_type, body) in [
            ("/", "text/html; charset=utf-8", INDEX),
            ("/chat.js", "text/javascript; charset=utf-8", SCRIPT),
            ("/style.css", "text/css; charset=utf-8", STYLE),
        ] {
            let response = app()
                .oneshot(Request::builder().uri(path).body(Body::empty()).unwrap())
                .await
                .unwrap();
            assert_eq!(response.status(), StatusCode::OK);
            let headers = response.headers();
            assert_eq!(headers[header::CONTENT_TYPE], content_type);
            assert_eq!(headers[header::CONTENT_SECURITY_POLICY], CSP);
            assert_eq!(headers[header::X_CONTENT_TYPE_OPTIONS], "nosniff");
            assert_eq!(headers[header::REFERRER_POLICY], "no-referrer");
            assert_eq!(headers[header::CACHE_CONTROL], "no-store");
            assert!(!headers.contains_key(header::SET_COOKIE));
            let bytes = response.into_body().collect().await.unwrap().to_bytes();
            assert_eq!(bytes.as_ref(), body.as_bytes());
        }
    }

    #[tokio::test]
    async fn head_requests_have_headers_without_asset_bodies() {
        for path in ["/", "/chat.js", "/style.css"] {
            let response = app()
                .oneshot(
                    Request::builder()
                        .method("HEAD")
                        .uri(path)
                        .body(Body::empty())
                        .unwrap(),
                )
                .await
                .unwrap();
            assert_eq!(response.status(), StatusCode::OK);
            assert_eq!(response.headers()[header::CONTENT_SECURITY_POLICY], CSP);
            assert!(
                response
                    .into_body()
                    .collect()
                    .await
                    .unwrap()
                    .to_bytes()
                    .is_empty()
            );
        }
    }

    #[test]
    fn shell_uses_local_external_assets_and_strict_csp() {
        assert!(INDEX.contains("<script type=\"module\" src=\"/chat.js\"></script>"));
        assert!(INDEX.contains("href=\"/style.css\""));
        assert!(!INDEX.contains("style=\""));
        assert!(!INDEX.contains("onclick="));
        assert!(!CSP.contains("unsafe-inline"));
        assert!(!CSP.contains("unsafe-eval"));
        for directive in [
            "default-src 'self'",
            "script-src 'self'",
            "style-src 'self'",
            "img-src 'self' data: blob:",
            "connect-src 'self'",
            "object-src 'none'",
            "base-uri 'none'",
            "frame-ancestors 'none'",
        ] {
            assert!(CSP.split("; ").any(|value| value == directive));
        }
    }
}
