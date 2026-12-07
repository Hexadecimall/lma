//! LAN-only server mode: opens `lma s` to devices on your local network
//! without port-forwarding or exposing the server to the public internet (WWW).
use std::net::{IpAddr, Ipv4Addr, SocketAddr, UdpSocket};

use axum::{
    Json, Router,
    extract::{ConnectInfo, Request},
    http::{HeaderMap, StatusCode},
    middleware::{self, Next},
    response::{IntoResponse, Response},
};
use serde_json::json;

const PROXY_HEADERS: &[&str] = &[
    "forwarded",
    "x-forwarded-for",
    "x-forwarded-host",
    "x-real-ip",
    "cf-connecting-ip",
    "true-client-ip",
    "fly-client-ip",
];

/// Returns true only for loopback, RFC 1918 private LAN, RFC 3927/4291 link-local,
/// RFC 4193 IPv6 ULA, and RFC 6598 private/mesh (CGNAT/Tailscale) addresses.
/// Public internet (WWW) addresses always return false.
pub(crate) fn is_lan_ip(ip: IpAddr) -> bool {
    match ip {
        IpAddr::V4(v4) => is_lan_ipv4(v4),
        IpAddr::V6(v6) => {
            if let Some(mapped) = v6.to_ipv4_mapped() {
                return is_lan_ipv4(mapped);
            }
            if v6.is_loopback() {
                return true;
            }
            let seg0 = v6.segments()[0];
            // fc00::/7 (Unique Local Address) or fe80::/10 (Link-Local)
            (seg0 & 0xfe00) == 0xfc00 || (seg0 & 0xffc0) == 0xfe80
        }
    }
}

fn is_lan_ipv4(v4: Ipv4Addr) -> bool {
    if v4.is_loopback() || v4.is_private() || v4.is_link_local() {
        return true;
    }
    let [a, b, ..] = v4.octets();
    // 100.64.0.0/10 (RFC 6598 shared/Tailscale private mesh; non-routable on public WWW)
    a == 100 && (b & 0b1100_0000) == 64
}

pub(crate) fn has_proxy_headers(headers: &HeaderMap) -> bool {
    PROXY_HEADERS.iter().any(|name| headers.contains_key(*name))
}

/// Ensure `--lan` never binds explicitly to a publicly routable IP address.
pub(crate) fn validate_lan_bind_host(host: &str) -> Result<(), String> {
    if matches!(host, "0.0.0.0" | "::" | "localhost") {
        return Ok(());
    }
    if let Ok(ip) = host.parse::<IpAddr>() {
        if is_lan_ip(ip) {
            return Ok(());
        }
        return Err(format!(
            "--lan cannot bind public address '{host}'; omit --host (binds 0.0.0.0) or specify a private LAN IP"
        ));
    }
    Err(format!(
        "--lan requires a private LAN IP or 0.0.0.0/::, not '{host}'"
    ))
}

/// Wrap an Axum router with a hard TCP-peer LAN filter. Even if a router had an
/// accidental port forward or reverse proxy, public/proxied peers get 403 Forbidden.
pub(crate) fn guard(router: Router) -> Router {
    router.layer(middleware::from_fn(enforce_lan_peer))
}

async fn enforce_lan_peer(request: Request, next: Next) -> Response {
    if has_proxy_headers(request.headers()) {
        return forbidden("LAN-only mode: proxied or forwarded requests are blocked");
    }
    let peer_ok = request
        .extensions()
        .get::<ConnectInfo<SocketAddr>>()
        .is_some_and(|ConnectInfo(addr)| is_lan_ip(addr.ip()));
    if !peer_ok {
        return forbidden("LAN-only mode: public internet connections are blocked");
    }
    next.run(request).await
}

fn forbidden(message: &str) -> Response {
    (
        StatusCode::FORBIDDEN,
        Json(json!({
            "error": {
                "type": "access_denied",
                "code": "lan_only",
                "message": message,
            }
        })),
    )
        .into_response()
}

/// Discover this machine's active private LAN IPv4 address using the OS routing
/// table (UDP connect does not transmit any network packets).
pub(crate) fn local_lan_ipv4() -> Option<Ipv4Addr> {
    for target in ["192.0.2.1:80", "10.255.255.255:80", "192.168.0.1:80"] {
        let Ok(socket) = UdpSocket::bind("0.0.0.0:0") else {
            continue;
        };
        if socket.connect(target).is_err() {
            continue;
        }
        if let Ok(SocketAddr::V4(local)) = socket.local_addr() {
            let ip = *local.ip();
            if !ip.is_loopback() && !ip.is_unspecified() && is_lan_ipv4(ip) {
                return Some(ip);
            }
        }
    }
    None
}

/// Discover a `<host>.local` mDNS/Bonjour hostname for LAN clients when available.
pub(crate) fn mdns_hostname() -> Option<String> {
    #[cfg(unix)]
    let raw = {
        let mut buf = [0u8; 256];
        // SAFETY: buffer is valid for buf.len() bytes; we enforce NUL termination below.
        let rc = unsafe { libc::gethostname(buf.as_mut_ptr().cast(), buf.len()) };
        if rc != 0 {
            return None;
        }
        let end = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
        String::from_utf8(buf[..end].to_vec()).ok()?
    };
    #[cfg(windows)]
    let raw = std::env::var("COMPUTERNAME").ok()?;

    let host = raw.trim().trim_end_matches('.');
    if host.is_empty()
        || host.eq_ignore_ascii_case("localhost")
        || host.chars().any(char::is_whitespace)
    {
        return None;
    }
    if host.ends_with(".local") {
        Some(host.to_string())
    } else if !host.contains('.') {
        Some(format!("{host}.local"))
    } else {
        None
    }
}

pub(crate) fn startup_banner(port: u16, bound_ip: IpAddr) -> String {
    let mut lines = vec![
        "LAN-only mode active (local/private network peers only; public WWW & proxied requests blocked)".to_string(),
        format!("  Local: http://127.0.0.1:{port}/"),
    ];
    let lan_ip = match bound_ip {
        IpAddr::V4(v4) if !v4.is_unspecified() && !v4.is_loopback() && is_lan_ipv4(v4) => Some(v4),
        _ => local_lan_ipv4(),
    };
    if let Some(ip) = lan_ip {
        lines.push(format!("  LAN:   http://{ip}:{port}/"));
    }
    if let Some(mdns) = mdns_hostname() {
        lines.push(format!("  mDNS:  http://{mdns}:{port}/"));
    }
    lines.join("\n")
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::{body::Body, routing::get};
    use tower::ServiceExt;

    #[test]
    fn classifies_lan_and_public_ips_strictly() {
        for allowed in [
            "127.0.0.1",
            "10.0.0.1",
            "10.255.255.254",
            "172.16.0.1",
            "172.31.255.254",
            "192.168.1.42",
            "169.254.12.34",
            "100.64.0.1",
            "100.127.255.254",
            "::1",
            "fd12:3456:789a::1",
            "fe80::1",
            "::ffff:192.168.1.42",
            "::ffff:10.0.0.5",
        ] {
            let ip: IpAddr = allowed.parse().unwrap();
            assert!(is_lan_ip(ip), "expected LAN IP allowed: {allowed}");
        }

        for blocked in [
            "8.8.8.8",
            "1.1.1.1",
            "93.184.216.34",
            "172.15.255.255",
            "172.32.0.1",
            "100.63.255.255",
            "100.128.0.1",
            "0.0.0.0",
            "::",
            "2606:4700:4700::1111",
            "::ffff:8.8.8.8",
        ] {
            let ip: IpAddr = blocked.parse().unwrap();
            assert!(!is_lan_ip(ip), "expected public IP blocked: {blocked}");
        }
    }

    #[test]
    fn validates_lan_bind_hosts() {
        assert!(validate_lan_bind_host("0.0.0.0").is_ok());
        assert!(validate_lan_bind_host("::").is_ok());
        assert!(validate_lan_bind_host("192.168.1.10").is_ok());
        assert!(validate_lan_bind_host("10.0.0.5").is_ok());
        assert!(validate_lan_bind_host("8.8.8.8").is_err());
        assert!(validate_lan_bind_host("example.com").is_err());
    }

    #[tokio::test]
    async fn guard_allows_lan_peers_and_blocks_public_or_proxied_requests() {
        let app = guard(Router::new().route("/ping", get(|| async { "ok" })));

        // Allowed LAN peer
        let mut req = Request::builder().uri("/ping").body(Body::empty()).unwrap();
        req.extensions_mut()
            .insert(ConnectInfo("192.168.1.50:54321".parse::<SocketAddr>().unwrap()));
        let resp = app.clone().oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK);

        // Blocked public WWW peer
        let mut req = Request::builder().uri("/ping").body(Body::empty()).unwrap();
        req.extensions_mut()
            .insert(ConnectInfo("8.8.8.8:54321".parse::<SocketAddr>().unwrap()));
        let resp = app.clone().oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::FORBIDDEN);

        // Blocked LAN peer carrying proxy forwarding headers
        let mut req = Request::builder()
            .uri("/ping")
            .header("x-forwarded-for", "8.8.8.8")
            .body(Body::empty())
            .unwrap();
        req.extensions_mut()
            .insert(ConnectInfo("192.168.1.50:54321".parse::<SocketAddr>().unwrap()));
        let resp = app.clone().oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::FORBIDDEN);

        // Blocked when ConnectInfo is absent
        let req = Request::builder().uri("/ping").body(Body::empty()).unwrap();
        let resp = app.oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::FORBIDDEN);
    }
}
