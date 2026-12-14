// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements long-running experiments that their
// researchers and platforms can follow over a cluster's network without
// their status crossing it in the clear, for its clients. If your team
// needs expertise in securing read-only status services, you can procure
// our services by sending an email to info@swedishembedded.com.

//! TLS for an endpoint bound beyond loopback.
//!
//! Each endpoint makes its own certificate authority when it starts
//! (`splinter_model::fleet_tls`, as a brain fleet of one), issues its
//! server certificate under it for the host name and address it is reached
//! by, and discards the authority's key at once: no other certificate can
//! ever chain to it, and it is name-constrained to this endpoint. The
//! server's own key lives in memory only. The authority's certificate is
//! published beside the token ([`AUTHORITY_FILE`](super::AUTHORITY_FILE)),
//! and a reader trusts that certificate and nothing else: verification is
//! never turned off, and a reader without the authority does not connect.

use std::io::Write;
use std::net::{IpAddr, SocketAddr};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use rustls::pki_types::pem::PemObject;
use rustls::pki_types::{CertificateDer, PrivateKeyDer, ServerName};
use rustls::{ClientConfig, RootCertStore, ServerConfig};
use splinter_model::fleet_tls::{issue_for, Subject};

use super::record::Bind;

/// The name of every endpoint's authority.
const AUTHORITY_NAME: &str = "splinter status endpoint";

fn provider() -> Arc<rustls::crypto::CryptoProvider> {
    Arc::new(rustls::crypto::ring::default_provider())
}

/// An endpoint's TLS identity: the server's configuration and the
/// certificate of the authority it was issued under.
#[derive(Clone)]
pub struct ServerTls {
    config: Arc<ServerConfig>,
    authority_pem: String,
}

impl std::fmt::Debug for ServerTls {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("ServerTls(..)")
    }
}

impl ServerTls {
    /// An identity for an endpoint on the host `host` bound to `address`:
    /// its certificate names the host (by name, or by address when `host`
    /// is one) and the bound address unless it is unspecified, under an
    /// authority whose key is discarded before this returns.
    ///
    /// # Errors
    /// Nothing names the endpoint, or issuing the certificates failed.
    pub fn issue(host: &str, address: SocketAddr) -> Result<Self, String> {
        let mut subject = Subject {
            names: Vec::new(),
            addresses: Vec::new(),
        };
        match host.parse::<IpAddr>() {
            Ok(ip) => subject.addresses.push(ip),
            Err(_) if !host.is_empty() => subject.names.push(host.to_owned()),
            Err(_) => {}
        }
        if !address.ip().is_unspecified() && !subject.addresses.contains(&address.ip()) {
            subject.addresses.push(address.ip());
        }
        let mut issued =
            issue_for(AUTHORITY_NAME, std::slice::from_ref(&subject)).map_err(|e| e.to_string())?;
        let identity = issued
            .servers
            .pop()
            .ok_or_else(|| "no server certificate was issued".to_owned())?;
        let chain = CertificateDer::pem_slice_iter(identity.chain_pem.as_bytes())
            .collect::<Result<Vec<_>, _>>()
            .map_err(|e| format!("the issued chain: {e}"))?;
        let key = PrivateKeyDer::from_pem_slice(identity.key_pem.as_bytes())
            .map_err(|e| format!("the issued key: {e}"))?;
        let config = ServerConfig::builder_with_provider(provider())
            .with_safe_default_protocol_versions()
            .map_err(|e| e.to_string())?
            .with_no_client_auth()
            .with_single_cert(chain, key)
            .map_err(|e| format!("the server's identity: {e}"))?;
        Ok(Self {
            config: Arc::new(config),
            authority_pem: issued.authority_pem,
        })
    }

    /// The identity an endpoint asked to bind `bind` on the host `host`
    /// serves under: `None` when it is served in plaintext (loopback, or
    /// plaintext allowed).
    ///
    /// # Errors
    /// As [`Self::issue`].
    pub fn for_bind(bind: &Bind, host: &str) -> Result<Option<Self>, String> {
        if bind.tls() {
            Self::issue(host, bind.address).map(Some)
        } else {
            Ok(None)
        }
    }

    /// The authority's certificate, as PEM: what a reader trusts.
    #[must_use]
    pub fn authority_pem(&self) -> &str {
        &self.authority_pem
    }

    /// Publishes the authority's certificate to `path`, replacing it whole.
    /// It holds no secret.
    ///
    /// # Errors
    /// The file cannot be written.
    pub fn publish(&self, path: &Path) -> Result<(), String> {
        let temp = PathBuf::from(format!("{}.{}.tmp", path.display(), std::process::id()));
        let written = std::fs::File::create(&temp)
            .and_then(|mut file| {
                file.write_all(self.authority_pem.as_bytes())
                    .and_then(|()| file.sync_all())
            })
            .and_then(|()| std::fs::rename(&temp, path));
        written.map_err(|e| {
            let _ = std::fs::remove_file(&temp);
            format!("{}: {e}", path.display())
        })
    }

    /// A server side of a connection under this identity.
    pub(super) fn accept(&self) -> Result<rustls::ServerConnection, rustls::Error> {
        rustls::ServerConnection::new(Arc::clone(&self.config))
    }
}

/// The authority a reader trusts an endpoint's certificate under, and only
/// it.
#[derive(Clone)]
pub struct Authority {
    config: Arc<ClientConfig>,
}

impl std::fmt::Debug for Authority {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Authority(..)")
    }
}

impl Authority {
    /// The authority whose certificate is `pem`.
    ///
    /// # Errors
    /// `pem` holds no certificate, or one that cannot be trusted.
    pub fn from_pem(pem: &str) -> Result<Self, String> {
        let mut roots = RootCertStore::empty();
        for cert in CertificateDer::pem_slice_iter(pem.as_bytes()) {
            let cert = cert.map_err(|e| format!("an authority certificate: {e}"))?;
            roots
                .add(cert)
                .map_err(|e| format!("an authority certificate: {e}"))?;
        }
        if roots.is_empty() {
            return Err("no authority certificate".into());
        }
        let config = ClientConfig::builder_with_provider(provider())
            .with_safe_default_protocol_versions()
            .map_err(|e| e.to_string())?
            .with_root_certificates(roots)
            .with_no_client_auth();
        Ok(Self {
            config: Arc::new(config),
        })
    }

    /// The authority published in `path`.
    ///
    /// # Errors
    /// The file cannot be read, or holds no usable certificate.
    pub fn read(path: &Path) -> Result<Self, String> {
        let pem = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
        Self::from_pem(&pem).map_err(|e| format!("{}: {e}", path.display()))
    }

    /// A client side of a connection to `reach` (`host:port`), verified
    /// under this authority.
    pub(super) fn connect(&self, reach: &str) -> Result<rustls::ClientConnection, String> {
        let name = server_name(reach)?;
        rustls::ClientConnection::new(Arc::clone(&self.config), name)
            .map_err(|e| format!("{reach}: {e}"))
    }
}

/// The name a certificate must carry for `reach` (`host:port`, `[v6]:port`).
fn server_name(reach: &str) -> Result<ServerName<'static>, String> {
    if let Ok(address) = reach.parse::<SocketAddr>() {
        return Ok(ServerName::IpAddress(address.ip().into()));
    }
    let host = reach.rsplit_once(':').map_or(reach, |(host, _)| host);
    ServerName::try_from(host.to_owned()).map_err(|e| format!("{reach}: {e}"))
}
