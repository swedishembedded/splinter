// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements learning systems whose model servers on a
// cluster speak TLS to each other and to their clients with no certificate
// infrastructure to set up, for its clients. If your team needs expertise
// in securing model traffic across the nodes of an allocation, you can
// procure our services by sending an email to info@swedishembedded.com.

//! The certificates a brain fleet, or a status endpoint, serves TLS with.
//!
//! A fleet makes its own certificate authority when it starts, issues one
//! server certificate per node (its name and its address as subject
//! alternative names), and discards the authority's key: no further
//! certificate can ever chain to it. The authority is also name-constrained
//! to the fleet's nodes, so even its certificate vouches for nothing else.
//! The clients of this process trust it (and only it adds to their roots);
//! everything else stays verified as before. A status endpoint is issued
//! the same way, as a fleet of one ([`issue_for`]).

use std::net::IpAddr;

use rcgen::{
    BasicConstraints, CertificateParams, CidrSubnet, DistinguishedName, DnType,
    ExtendedKeyUsagePurpose, GeneralSubtree, IsCa, Issuer, KeyPair, KeyUsagePurpose,
    NameConstraints, SanType,
};

use crate::error::PolicyError;

/// A node's server identity: its certificate chain and private key, as PEM.
pub struct ServerIdentity {
    /// The node's certificate, then the authority's.
    pub chain_pem: String,
    /// The node's private key (PKCS #8).
    pub key_pem: String,
}

/// The authority's certificate and one identity per node, in `nodes`' order.
pub struct FleetCertificates {
    /// The authority every server certificate chains to, as PEM.
    pub authority_pem: String,
    /// The servers' identities.
    pub servers: Vec<ServerIdentity>,
}

/// What one server certificate names: the host names and the addresses a
/// client reaches the server by (at least one of either).
pub struct Subject {
    /// Its host names.
    pub names: Vec<String>,
    /// Its addresses.
    pub addresses: Vec<IpAddr>,
}

fn refused(authority: &str, reason: String) -> PolicyError {
    PolicyError::Endpoint {
        url: authority.into(),
        reason: format!("making the certificates of {authority}: {reason}"),
    }
}

/// Issues the fleet's certificates for `nodes` (name and address of each).
/// The authority's key lives only for the length of this call.
///
/// # Errors
/// A name is not usable as a certificate name, or signing failed.
pub fn issue(nodes: &[(String, IpAddr)]) -> Result<FleetCertificates, PolicyError> {
    let subjects: Vec<Subject> = nodes
        .iter()
        .map(|(node, address)| Subject {
            names: vec![node.clone()],
            addresses: vec![*address],
        })
        .collect();
    issue_for("splinter brain fleet", &subjects)
}

/// Issues an authority named `authority`, constrained to `subjects`, and
/// one server certificate per subject, in their order. The authority's key
/// lives only for the length of this call.
///
/// # Errors
/// A subject names nothing, a name is not usable as a certificate name, or
/// signing failed.
pub fn issue_for(authority: &str, subjects: &[Subject]) -> Result<FleetCertificates, PolicyError> {
    let refused = |reason: String| refused(authority, reason);
    let authority_name = authority;
    let authority_key = KeyPair::generate().map_err(|e| refused(e.to_string()))?;
    let mut authority = CertificateParams::new(Vec::new()).map_err(|e| refused(e.to_string()))?;
    authority.is_ca = IsCa::Ca(BasicConstraints::Constrained(0));
    authority.key_usages = vec![KeyUsagePurpose::KeyCertSign, KeyUsagePurpose::CrlSign];
    let mut name = DistinguishedName::new();
    name.push(DnType::CommonName, authority_name);
    authority.distinguished_name = name;
    authority.name_constraints = Some(NameConstraints {
        permitted_subtrees: subjects
            .iter()
            .flat_map(|subject| {
                let names = subject.names.iter().cloned().map(GeneralSubtree::DnsName);
                let addresses = subject.addresses.iter().map(|address| {
                    GeneralSubtree::IpAddress(CidrSubnet::from_addr_prefix(
                        *address,
                        if address.is_ipv4() { 32 } else { 128 },
                    ))
                });
                names.chain(addresses).collect::<Vec<_>>()
            })
            .collect(),
        excluded_subtrees: Vec::new(),
    });
    let authority_cert = authority
        .self_signed(&authority_key)
        .map_err(|e| refused(e.to_string()))?;
    let authority_pem = authority_cert.pem();
    let issuer = Issuer::new(authority, authority_key);
    let mut servers = Vec::with_capacity(subjects.len());
    for subject in subjects {
        let node = match (subject.names.first(), subject.addresses.first()) {
            (Some(name), _) => name.clone(),
            (None, Some(address)) => address.to_string(),
            (None, None) => return Err(refused("a server named by nothing".into())),
        };
        let key = KeyPair::generate().map_err(|e| refused(e.to_string()))?;
        let mut params = CertificateParams::new(subject.names.clone())
            .map_err(|e| refused(format!("{node}: {e}")))?;
        params
            .subject_alt_names
            .extend(subject.addresses.iter().copied().map(SanType::IpAddress));
        // What a strict verifier (OpenSSL's X.509 strict mode, Python's
        // default since 3.13) asks of a server certificate.
        params.use_authority_key_identifier_extension = true;
        params.key_usages = vec![KeyUsagePurpose::DigitalSignature];
        params.extended_key_usages = vec![ExtendedKeyUsagePurpose::ServerAuth];
        let mut distinguished = DistinguishedName::new();
        distinguished.push(DnType::CommonName, node.as_str());
        params.distinguished_name = distinguished;
        let cert = params
            .signed_by(&key, &issuer)
            .map_err(|e| refused(format!("{node}: {e}")))?;
        servers.push(ServerIdentity {
            chain_pem: format!("{}{}", cert.pem(), authority_pem),
            key_pem: key.serialize_pem(),
        });
    }
    Ok(FleetCertificates {
        authority_pem,
        servers,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_node_gets_a_chain_to_one_authority_whose_key_is_not_kept() {
        let issued = issue(&[
            ("n442".into(), "10.150.4.178".parse().unwrap()),
            ("n467".into(), "10.150.4.240".parse().unwrap()),
        ])
        .unwrap();
        assert_eq!(issued.servers.len(), 2);
        assert!(issued.authority_pem.contains("BEGIN CERTIFICATE"));
        for server in &issued.servers {
            assert_eq!(server.chain_pem.matches("BEGIN CERTIFICATE").count(), 2);
            assert!(server.chain_pem.ends_with(&issued.authority_pem));
            assert!(server.key_pem.contains("PRIVATE KEY"));
        }
        assert_ne!(issued.servers[0].key_pem, issued.servers[1].key_pem);
    }
}
