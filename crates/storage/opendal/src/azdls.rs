// Licensed to the Apache Software Foundation (ASF) under one
// or more contributor license agreements.  See the NOTICE file
// distributed with this work for additional information
// regarding copyright ownership.  The ASF licenses this file
// to you under the Apache License, Version 2.0 (the
// "License"); you may not use this file except in compliance
// with the License.  You may obtain a copy of the License at
//
//   http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing,
// software distributed under the License is distributed on an
// "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
// KIND, either express or implied.  See the License for the
// specific language governing permissions and limitations
// under the License.

use std::borrow::Cow;
use std::collections::HashMap;
use std::fmt::{Debug, Display};
use std::str::FromStr;
use std::sync::Arc;

use iceberg::io::{
    ADLS_ACCOUNT_KEY, ADLS_ACCOUNT_NAME, ADLS_AUTHORITY_HOST, ADLS_CLIENT_ID, ADLS_CLIENT_SECRET,
    ADLS_CONNECTION_STRING, ADLS_SAS_TOKEN, ADLS_TENANT_ID,
};
use iceberg::{Error, ErrorKind, Result};
use opendal::Configurator;
use opendal::services::AzdlsConfig;
use serde::{Deserialize, Serialize};
use url::Url;

use crate::utils::from_opendal_error;

/// Local version of `ensure_data_valid` macro since the iceberg crate's macro
/// uses `$crate::error::Error` paths that don't resolve from external crates
/// (the `error` module is private).
macro_rules! ensure_data_valid {
    ($cond:expr, $fmt:literal, $($arg:tt)*) => {
        if !$cond {
            return Err(Error::new(ErrorKind::DataInvalid, format!($fmt, $($arg)*)));
        }
    };
}

/// Parses adls.* prefixed configuration properties.
pub(crate) fn azdls_config_parse(mut properties: HashMap<String, String>) -> Result<AzdlsConfig> {
    let mut config = AzdlsConfig::default();

    if let Some(_conn_str) = properties.remove(ADLS_CONNECTION_STRING) {
        return Err(Error::new(
            ErrorKind::FeatureUnsupported,
            "Azdls: connection string currently not supported",
        ));
    }

    if let Some(account_name) = properties.remove(ADLS_ACCOUNT_NAME) {
        config.account_name = Some(account_name);
    }

    if let Some(account_key) = properties.remove(ADLS_ACCOUNT_KEY) {
        config.account_key = Some(account_key);
    }

    if let Some(sas_token) = properties.remove(ADLS_SAS_TOKEN) {
        config.sas_token = normalize_sas_token(&sas_token);
    }

    if let Some(tenant_id) = properties.remove(ADLS_TENANT_ID) {
        config.tenant_id = Some(tenant_id);
    }

    if let Some(client_id) = properties.remove(ADLS_CLIENT_ID) {
        config.client_id = Some(client_id);
    }

    if let Some(client_secret) = properties.remove(ADLS_CLIENT_SECRET) {
        config.client_secret = Some(client_secret);
    }

    if let Some(authority_host) = properties.remove(ADLS_AUTHORITY_HOST) {
        config.authority_host = Some(authority_host);
    }

    Ok(config)
}

/// Prefix of the per-account SAS token properties, `adls.sas-token.<account host>`, that
/// iceberg-java's `ADLSFileIO` reads and REST catalogs vend.
pub(crate) const ADLS_SAS_TOKEN_PREFIX: &str = "adls.sas-token.";

/// SAS tokens from `adls.sas-token.<account>` properties, keyed by the lowercased account host
/// (`<account>.dfs.core.windows.net`) or bare account name that follows the prefix.
///
/// Built from a map of account to token, which it normalizes as `adls.sas-token.<account>`
/// properties are: lowercased accounts, tokens without surrounding whitespace or a leading `?`,
/// and no blank account or token. `Debug` prints the accounts only, never the tokens.
#[derive(Clone, Default, PartialEq, Eq, Serialize)]
#[serde(transparent)]
pub struct AzdlsAccountSasTokens(Arc<HashMap<String, String>>);

impl From<HashMap<String, String>> for AzdlsAccountSasTokens {
    fn from(tokens: HashMap<String, String>) -> Self {
        let mut entries: Vec<(String, String)> = tokens.into_iter().collect();
        // Accounts that differ only in case collide once lowercased: the last in order wins.
        entries.sort();
        Self(Arc::new(
            entries
                .into_iter()
                .filter(|(account, _)| !account.is_empty())
                .filter_map(|(account, token)| {
                    Some((account.to_ascii_lowercase(), normalize_sas_token(&token)?))
                })
                .collect(),
        ))
    }
}

impl<'de> Deserialize<'de> for AzdlsAccountSasTokens {
    fn deserialize<D: serde::Deserializer<'de>>(
        deserializer: D,
    ) -> std::result::Result<Self, D::Error> {
        HashMap::<String, String>::deserialize(deserializer).map(Self::from)
    }
}

impl AzdlsAccountSasTokens {
    fn get(&self, account: &str) -> Option<&str> {
        self.0.get(account).map(String::as_str)
    }

    fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
}

impl Debug for AzdlsAccountSasTokens {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let mut accounts: Vec<&String> = self.0.keys().collect();
        accounts.sort();
        f.debug_set().entries(accounts).finish()
    }
}

/// A SAS token as the request signer appends it: without surrounding whitespace or the leading
/// `?` the Azure portal and SDKs include. `None` when nothing is left.
fn normalize_sas_token(token: &str) -> Option<String> {
    let token = token.trim();
    let token = token.strip_prefix('?').unwrap_or(token).trim();
    (!token.is_empty()).then(|| token.to_string())
}

/// Collects the `adls.sas-token.<account>` properties.
pub(crate) fn azdls_account_sas_tokens_parse(
    properties: &HashMap<String, String>,
) -> AzdlsAccountSasTokens {
    properties
        .iter()
        .filter_map(|(key, value)| {
            let account = key.strip_prefix(ADLS_SAS_TOKEN_PREFIX)?;
            Some((account.to_string(), value.clone()))
        })
        .collect::<HashMap<_, _>>()
        .into()
}

/// The configuration for `path`: when `account_sas_tokens` holds a token for the path's
/// account, that token alone for that account, as iceberg-java's `ADLSFileIO` authenticates. A
/// configured endpoint that names another storage account is dropped, so the token is sent to
/// the path's account only.
pub(crate) fn azdls_effective_config<'a>(
    config: &'a AzdlsConfig,
    path: &AzureStoragePath,
    account_sas_tokens: &AzdlsAccountSasTokens,
) -> Cow<'a, AzdlsConfig> {
    match path.account_sas_token(account_sas_tokens) {
        Some(sas_token) => Cow::Owned(AzdlsConfig {
            account_name: Some(path.account_name.clone()),
            sas_token: Some(sas_token.to_string()),
            account_key: None,
            client_id: None,
            client_secret: None,
            tenant_id: None,
            authority_host: None,
            endpoint: config
                .endpoint
                .clone()
                .filter(|endpoint| !names_other_storage_account(endpoint, &path.account_name)),
            ..config.clone()
        }),
        None => Cow::Borrowed(config),
    }
}

/// True when `endpoint`'s host is a storage account host (`<account>.<dfs|blob>.<suffix>`) of an
/// account other than `account`. A host of another shape, such as a proxy, names no account.
fn names_other_storage_account(endpoint: &str, account: &str) -> bool {
    let Some(host) = Url::parse(endpoint)
        .ok()
        .and_then(|url| url.host_str().map(str::to_ascii_lowercase))
    else {
        return false;
    };
    let mut labels = host.split('.');
    match (labels.next(), labels.next(), labels.next()) {
        (Some(endpoint_account), Some("dfs" | "blob"), Some(_)) => endpoint_account != account,
        _ => false,
    }
}

/// Builds an OpenDAL operator from the AzdlsConfig and path.
///
/// A SAS token in `account_sas_tokens` for the path's account replaces the configured
/// credentials.
///
/// The path is expected to include the scheme in a format like:
/// `abfss://<myfs>@<myaccount>.dfs.core.windows.net/mydir/myfile.parquet`.
pub(crate) fn azdls_create_operator<'a>(
    absolute_path: &'a str,
    config: &AzdlsConfig,
    account_sas_tokens: &AzdlsAccountSasTokens,
) -> Result<(opendal::Operator, &'a str)> {
    let path = absolute_path.parse::<AzureStoragePath>()?;
    let config = azdls_effective_config(config, &path, account_sas_tokens);
    match_path_with_config(&path, &config)?;

    let op = azdls_config_build(&config, &path)?;

    // Paths to files in ADLS tend to be written in fully qualified form,
    // including their filesystem and account name.
    // OpenDAL's operator methods expect only the relative path, so we split it
    // off and save it for later use.
    let relative_path = path.relative_path(absolute_path);

    Ok((op, relative_path))
}

/// Note that `abf[s]` and `wasb[s]` variants have different implications:
/// - `abfs[s]` is used to refer to files in ADLS Gen2, backed by blob storage;
///   paths are expected to contain the `dfs` storage service.
/// - `wasb[s]` is used to refer to files in Blob Storage directly; paths are
///   expected to contain the `blob` storage service.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum AzureStorageScheme {
    Abfs,
    Abfss,
    Wasb,
    Wasbs,
}

impl AzureStorageScheme {
    // Returns the respective encrypted or plain-text HTTP scheme.
    pub fn as_http_scheme(&self) -> &str {
        match self {
            AzureStorageScheme::Abfs | AzureStorageScheme::Wasb => "http",
            AzureStorageScheme::Abfss | AzureStorageScheme::Wasbs => "https",
        }
    }
}

impl Display for AzureStorageScheme {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            AzureStorageScheme::Abfs => write!(f, "abfs"),
            AzureStorageScheme::Abfss => write!(f, "abfss"),
            AzureStorageScheme::Wasb => write!(f, "wasb"),
            AzureStorageScheme::Wasbs => write!(f, "wasbs"),
        }
    }
}

impl FromStr for AzureStorageScheme {
    type Err = Error;

    fn from_str(s: &str) -> Result<Self> {
        match s {
            "abfs" => Ok(AzureStorageScheme::Abfs),
            "abfss" => Ok(AzureStorageScheme::Abfss),
            "wasb" => Ok(AzureStorageScheme::Wasb),
            "wasbs" => Ok(AzureStorageScheme::Wasbs),
            _ => Err(Error::new(
                ErrorKind::DataInvalid,
                format!("Unexpected Azure Storage scheme: {s}"),
            )),
        }
    }
}

/// Validates whether the given path matches what's configured for the backend.
pub(crate) fn match_path_with_config(path: &AzureStoragePath, config: &AzdlsConfig) -> Result<()> {
    if let Some(ref configured_account_name) = config.account_name {
        ensure_data_valid!(
            path.account_name
                .eq_ignore_ascii_case(configured_account_name),
            "Storage::Azdls: Account name mismatch: configured {}, path {}",
            configured_account_name,
            path.account_name
        );
    }

    if let Some(ref configured_endpoint) = config.endpoint {
        let passed_http_scheme = path.scheme.as_http_scheme();
        ensure_data_valid!(
            configured_endpoint.starts_with(passed_http_scheme),
            "Storage::Azdls: Endpoint {} does not use the expected http scheme {}.",
            configured_endpoint,
            passed_http_scheme
        );

        let ends_with_expected_suffix = configured_endpoint
            .trim_end_matches('/')
            .to_ascii_lowercase()
            .ends_with(&path.endpoint_suffix);
        ensure_data_valid!(
            ends_with_expected_suffix,
            "Storage::Azdls: Endpoint suffix {} used with configured endpoint {}.",
            path.endpoint_suffix,
            configured_endpoint,
        );
    }

    Ok(())
}

fn azdls_config_build(config: &AzdlsConfig, path: &AzureStoragePath) -> Result<opendal::Operator> {
    let mut builder = config.clone().into_builder();

    if config.endpoint.is_none() {
        // If no endpoint is provided, we construct it from the fully-qualified path.
        builder = builder.endpoint(&path.as_endpoint());
    }
    builder = builder.filesystem(&path.filesystem);

    opendal::Operator::new(builder).map_err(from_opendal_error)
}

/// Represents a fully qualified path to blob/ file in Azure Storage.
#[derive(Debug, PartialEq)]
pub(crate) struct AzureStoragePath {
    /// The scheme of the URL, e.g., `abfss`, `abfs`, `wasbs`, or `wasb`.
    scheme: AzureStorageScheme,

    /// Under Blob Storage, this is considered the _container_.
    filesystem: String,

    account_name: String,

    /// The endpoint suffix, e.g., `core.windows.net` for the public cloud
    /// endpoint.
    endpoint_suffix: String,

    /// Path to the file.
    ///
    /// It is relative to the `root` of the `AzdlsConfig`.
    pub(crate) path: String,
}

impl AzureStoragePath {
    /// Converts the AzureStoragePath into a full endpoint URL.
    ///
    /// This is possible because the path is fully qualified.
    fn as_endpoint(&self) -> String {
        format!(
            "{}://{}.dfs.{}",
            self.scheme.as_http_scheme(),
            self.account_name,
            self.endpoint_suffix
        )
    }

    /// The SAS token for this path's account: the one keyed by its host
    /// (`<account>.<dfs|blob>.<endpoint-suffix>`), else the one keyed by the bare account name.
    fn account_sas_token<'a>(&self, tokens: &'a AzdlsAccountSasTokens) -> Option<&'a str> {
        if tokens.is_empty() {
            return None;
        }
        let service = match self.scheme {
            AzureStorageScheme::Abfs | AzureStorageScheme::Abfss => "dfs",
            AzureStorageScheme::Wasb | AzureStorageScheme::Wasbs => "blob",
        };
        let host = format!("{}.{service}.{}", self.account_name, self.endpoint_suffix);
        tokens.get(&host).or_else(|| tokens.get(&self.account_name))
    }

    /// The part of `absolute_path` below the filesystem, without a leading `/`,
    /// like the relative paths of the other backends.
    pub(crate) fn relative_path<'a>(&self, absolute_path: &'a str) -> &'a str {
        let path = &absolute_path[absolute_path.len() - self.path.len()..];
        path.strip_prefix('/').unwrap_or(path)
    }
}

impl FromStr for AzureStoragePath {
    type Err = Error;

    fn from_str(path: &str) -> Result<Self> {
        let url = Url::parse(path)?;

        let filesystem = url.username();
        ensure_data_valid!(
            !filesystem.is_empty(),
            "AzureStoragePath: No container or filesystem name in path: {}",
            path
        );

        // `abfs[s]` and `wasb[s]` are not special URL schemes, so `Url` keeps the host's case;
        // host names are case-insensitive.
        let (account_name, storage_service, endpoint_suffix) = parse_azure_storage_endpoint(&url)?;
        let scheme =
            validate_storage_and_scheme(&storage_service.to_ascii_lowercase(), url.scheme())?;

        Ok(AzureStoragePath {
            scheme,
            filesystem: filesystem.to_string(),
            account_name: account_name.to_ascii_lowercase(),
            endpoint_suffix: endpoint_suffix.to_ascii_lowercase(),
            path: url.path().to_string(),
        })
    }
}

fn parse_azure_storage_endpoint(url: &Url) -> Result<(&str, &str, &str)> {
    let host = url.host_str().ok_or(Error::new(
        ErrorKind::DataInvalid,
        "AzureStoragePath: No host",
    ))?;

    let (account_name, endpoint) = host.split_once('.').ok_or(Error::new(
        ErrorKind::DataInvalid,
        "AzureStoragePath: No account name",
    ))?;
    if account_name.is_empty() {
        return Err(Error::new(
            ErrorKind::DataInvalid,
            "AzureStoragePath: No account name",
        ));
    }

    let (storage, endpoint_suffix) = endpoint.split_once('.').ok_or(Error::new(
        ErrorKind::DataInvalid,
        "AzureStoragePath: No storage service",
    ))?;

    Ok((account_name, storage, endpoint_suffix))
}

fn validate_storage_and_scheme(
    storage_service: &str,
    scheme_str: &str,
) -> Result<AzureStorageScheme> {
    let scheme = scheme_str.parse::<AzureStorageScheme>()?;
    match scheme {
        AzureStorageScheme::Abfss | AzureStorageScheme::Abfs => {
            ensure_data_valid!(
                storage_service == "dfs",
                "AzureStoragePath: Unexpected storage service for abfs[s]: {}",
                storage_service
            );
            Ok(scheme)
        }
        AzureStorageScheme::Wasbs | AzureStorageScheme::Wasb => {
            ensure_data_valid!(
                storage_service == "blob",
                "AzureStoragePath: Unexpected storage service for wasb[s]: {}",
                storage_service
            );
            Ok(scheme)
        }
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use opendal::services::AzdlsConfig;

    use super::{
        Arc, AzdlsAccountSasTokens, AzureStoragePath, AzureStorageScheme,
        azdls_account_sas_tokens_parse, azdls_config_parse, azdls_create_operator,
        azdls_effective_config, match_path_with_config,
    };

    #[test]
    fn test_azdls_config_parse() {
        let test_cases = vec![
            (
                "account name and key",
                HashMap::from([
                    (super::ADLS_ACCOUNT_NAME.to_string(), "test".to_string()),
                    (super::ADLS_ACCOUNT_KEY.to_string(), "secret".to_string()),
                ]),
                Some(AzdlsConfig {
                    account_name: Some("test".to_string()),
                    account_key: Some("secret".to_string()),
                    ..Default::default()
                }),
            ),
            (
                "account name and SAS token",
                HashMap::from([
                    (super::ADLS_ACCOUNT_NAME.to_string(), "test".to_string()),
                    (super::ADLS_SAS_TOKEN.to_string(), "token".to_string()),
                ]),
                Some(AzdlsConfig {
                    account_name: Some("test".to_string()),
                    sas_token: Some("token".to_string()),
                    ..Default::default()
                }),
            ),
            (
                "account name and ADD credentials",
                HashMap::from([
                    (super::ADLS_ACCOUNT_NAME.to_string(), "test".to_string()),
                    (super::ADLS_CLIENT_ID.to_string(), "abcdef".to_string()),
                    (super::ADLS_CLIENT_SECRET.to_string(), "secret".to_string()),
                    (super::ADLS_TENANT_ID.to_string(), "12345".to_string()),
                ]),
                Some(AzdlsConfig {
                    account_name: Some("test".to_string()),
                    client_id: Some("abcdef".to_string()),
                    client_secret: Some("secret".to_string()),
                    tenant_id: Some("12345".to_string()),
                    ..Default::default()
                }),
            ),
        ];

        for (name, properties, expected) in test_cases {
            let config = azdls_config_parse(properties);
            match expected {
                Some(expected_config) => {
                    assert!(config.is_ok(), "Test case {name} failed: {config:?}");
                    assert_eq!(config.unwrap(), expected_config, "Test case: {name}");
                }
                None => {
                    assert!(config.is_err(), "Test case {name} expected error.");
                }
            }
        }
    }

    #[test]
    fn test_azdls_create_operator() {
        let test_cases = vec![
            (
                "basic",
                (
                    "abfss://myfs@myaccount.dfs.core.windows.net/path/to/file.parquet",
                    AzdlsConfig {
                        account_name: Some("myaccount".to_string()),
                        endpoint: Some("https://myaccount.dfs.core.windows.net".to_string()),
                        ..Default::default()
                    },
                ),
                Some(("myfs", "path/to/file.parquet")),
            ),
            (
                "filesystem root",
                (
                    "abfss://myfs@myaccount.dfs.core.windows.net/",
                    AzdlsConfig {
                        account_name: Some("myaccount".to_string()),
                        endpoint: Some("https://myaccount.dfs.core.windows.net".to_string()),
                        ..Default::default()
                    },
                ),
                Some(("myfs", "")),
            ),
            (
                "different account",
                (
                    "abfss://myfs@anotheraccount.dfs.core.windows.net/path/to/file.parquet",
                    AzdlsConfig {
                        account_name: Some("myaccount".to_string()),
                        endpoint: Some("https://myaccount.dfs.core.windows.net".to_string()),
                        ..Default::default()
                    },
                ),
                None,
            ),
            (
                "incompatible scheme for endpoint",
                (
                    // `abfss` implies https; configured endpoint is plain http.
                    "abfss://myfs@myaccount.dfs.core.windows.net/path/to/file.parquet",
                    AzdlsConfig {
                        account_name: Some("myaccount".to_string()),
                        endpoint: Some("http://myaccount.dfs.core.windows.net".to_string()),
                        ..Default::default()
                    },
                ),
                None,
            ),
            (
                "different endpoint suffix",
                (
                    "abfss://somefs@myaccount.dfs.core.windows.net/path/to/file.parquet",
                    AzdlsConfig {
                        account_name: Some("myaccount".to_string()),
                        endpoint: Some("https://myaccount.dfs.core.chinacloudapi.cn".to_string()),
                        ..Default::default()
                    },
                ),
                None,
            ),
            (
                "endpoint inferred from fully qualified path",
                (
                    "abfs://myfs@myaccount.dfs.core.windows.net/path/to/file.parquet",
                    AzdlsConfig {
                        filesystem: "myfs".to_string(),
                        account_name: Some("myaccount".to_string()),
                        endpoint: None,
                        ..Default::default()
                    },
                ),
                Some(("myfs", "path/to/file.parquet")),
            ),
            (
                "scheme differs from a previously-configured one is accepted",
                (
                    // No configured scheme exists anymore; both abfss and wasbs
                    // should be accepted by the same storage.
                    "wasbs://myfs@myaccount.blob.core.windows.net/path/to/file.parquet",
                    AzdlsConfig {
                        account_name: Some("myaccount".to_string()),
                        endpoint: Some("https://myaccount.blob.core.windows.net".to_string()),
                        ..Default::default()
                    },
                ),
                Some(("myfs", "path/to/file.parquet")),
            ),
        ];

        for (name, input, expected) in test_cases {
            let result =
                azdls_create_operator(input.0, &input.1, &AzdlsAccountSasTokens::default());
            match expected {
                Some((expected_filesystem, expected_path)) => {
                    assert!(result.is_ok(), "Test case {name} failed: {result:?}");

                    let (op, relative_path) = result.unwrap();
                    assert_eq!(op.info().name(), expected_filesystem);
                    assert_eq!(relative_path, expected_path);
                }
                None => {
                    assert!(result.is_err(), "Test case {name} expected error.");
                }
            }
        }
    }

    fn sas_tokens(entries: &[(&str, &str)]) -> AzdlsAccountSasTokens {
        AzdlsAccountSasTokens(Arc::new(
            entries
                .iter()
                .map(|(k, v)| (k.to_string(), v.to_string()))
                .collect(),
        ))
    }

    #[test]
    fn test_azdls_account_sas_tokens_parse() {
        let properties = HashMap::from([
            (
                "adls.sas-token.MyAccount.dfs.core.windows.net".to_string(),
                "host-token".to_string(),
            ),
            (
                "adls.sas-token.other".to_string(),
                " ?sv=1&sig=x ".to_string(),
            ),
            ("adls.sas-token.empty".to_string(), String::new()),
            ("adls.sas-token.question".to_string(), "?".to_string()),
            ("adls.sas-token.spaced".to_string(), " ? ".to_string()),
            ("adls.sas-token.".to_string(), "no-account".to_string()),
            (super::ADLS_SAS_TOKEN.to_string(), "generic".to_string()),
            (super::ADLS_ACCOUNT_KEY.to_string(), "key".to_string()),
        ]);

        assert_eq!(
            azdls_account_sas_tokens_parse(&properties),
            sas_tokens(&[
                ("myaccount.dfs.core.windows.net", "host-token"),
                ("other", "sv=1&sig=x"),
            ])
        );
    }

    #[test]
    fn test_azdls_config_parse_strips_sas_token_question_mark() {
        let config = azdls_config_parse(HashMap::from([(
            super::ADLS_SAS_TOKEN.to_string(),
            "?sv=1&sig=x".to_string(),
        )]))
        .unwrap();
        assert_eq!(config.sas_token.as_deref(), Some("sv=1&sig=x"));

        let config = azdls_config_parse(HashMap::from([(
            super::ADLS_SAS_TOKEN.to_string(),
            "?".to_string(),
        )]))
        .unwrap();
        assert_eq!(config.sas_token, None);
    }

    #[test]
    fn test_azdls_account_sas_tokens_debug_omits_tokens() {
        let tokens = sas_tokens(&[("b", "secret-b"), ("a", "secret-a")]);
        assert_eq!(format!("{tokens:?}"), r#"{"a", "b"}"#);
    }

    #[test]
    fn test_azure_storage_path_account_sas_token() {
        let tokens = sas_tokens(&[
            ("myaccount.dfs.core.windows.net", "dfs-host"),
            ("myaccount", "name"),
            ("blobonly", "blob-name"),
        ]);
        let test_cases = vec![
            (
                "host match wins over account name",
                "abfss://fs@MyAccount.dfs.core.windows.net/a.parquet",
                Some("dfs-host"),
            ),
            (
                "account name when the host has no token",
                "wasbs://fs@myaccount.blob.core.windows.net/a.parquet",
                Some("name"),
            ),
            (
                "account name for another cloud's suffix",
                "abfss://fs@blobonly.dfs.core.chinacloudapi.cn/a.parquet",
                Some("blob-name"),
            ),
            (
                "no token for the account",
                "abfss://fs@unknown.dfs.core.windows.net/a.parquet",
                None,
            ),
        ];

        for (name, path, expected) in test_cases {
            let path = path.parse::<AzureStoragePath>().unwrap();
            assert_eq!(path.account_sas_token(&tokens), expected, "{name}");
        }
    }

    #[test]
    fn test_azdls_account_sas_tokens_case_collision_is_deterministic() {
        let properties = HashMap::from([
            ("adls.sas-token.MyAcct".to_string(), "upper".to_string()),
            ("adls.sas-token.myacct".to_string(), "lower".to_string()),
        ]);
        assert_eq!(
            azdls_account_sas_tokens_parse(&properties),
            sas_tokens(&[("myacct", "lower")])
        );
    }

    #[test]
    fn test_azure_storage_path_host_is_case_insensitive() {
        let path = "abfss://fs@MyAcct.DFS.Core.Windows.Net/dir/f.parquet"
            .parse::<AzureStoragePath>()
            .unwrap();
        assert_eq!(
            path,
            AzureStoragePath {
                scheme: AzureStorageScheme::Abfss,
                filesystem: "fs".to_string(),
                account_name: "myacct".to_string(),
                endpoint_suffix: "core.windows.net".to_string(),
                path: "/dir/f.parquet".to_string(),
            }
        );

        let config = AzdlsConfig {
            account_name: Some("MyAcct".to_string()),
            endpoint: Some("https://MyAcct.dfs.Core.Windows.Net".to_string()),
            ..Default::default()
        };
        assert!(match_path_with_config(&path, &config).is_ok());
    }

    #[test]
    fn test_azdls_create_operator_account_sas_token_for_another_account() {
        let config = AzdlsConfig {
            account_name: Some("accta".to_string()),
            account_key: Some("key".to_string()),
            ..Default::default()
        };
        let path = "abfss://fs@acctb.dfs.core.windows.net/f.parquet";

        assert!(azdls_create_operator(path, &config, &AzdlsAccountSasTokens::default()).is_err());
        let tokens = sas_tokens(&[("acctb.dfs.core.windows.net", "sv=1&sig=x")]);
        assert!(azdls_create_operator(path, &config, &tokens).is_ok());
    }

    #[test]
    fn test_azdls_account_sas_tokens_deserialize_normalizes() {
        let tokens: AzdlsAccountSasTokens =
            serde_json::from_str(r#"{"MyAcct": " ?sv=1&sig=x ", "blank": "?", "": "no-account"}"#)
                .unwrap();
        assert_eq!(tokens, sas_tokens(&[("myacct", "sv=1&sig=x")]));
    }

    #[test]
    fn test_azdls_effective_config_drops_another_accounts_endpoint() {
        let tokens = sas_tokens(&[("acctb", "sv=1&sig=x")]);
        let path = "abfss://fs@acctb.dfs.core.windows.net/f.parquet"
            .parse::<AzureStoragePath>()
            .unwrap();
        let effective_endpoint = |endpoint: &str| {
            let config = AzdlsConfig {
                endpoint: Some(endpoint.to_string()),
                ..Default::default()
            };
            azdls_effective_config(&config, &path, &tokens)
                .endpoint
                .clone()
        };

        assert_eq!(
            effective_endpoint("https://accta.dfs.core.windows.net"),
            None
        );
        assert_eq!(
            effective_endpoint("https://AcctB.dfs.core.windows.net"),
            Some("https://AcctB.dfs.core.windows.net".to_string())
        );
        assert_eq!(
            effective_endpoint("https://proxy.example.com:8443"),
            Some("https://proxy.example.com:8443".to_string())
        );
    }

    #[test]
    fn test_azdls_effective_config_uses_account_sas_token_alone() {
        let config = AzdlsConfig {
            account_name: Some("myaccount".to_string()),
            account_key: Some("key".to_string()),
            sas_token: Some("generic".to_string()),
            client_id: Some("id".to_string()),
            client_secret: Some("secret".to_string()),
            tenant_id: Some("tenant".to_string()),
            authority_host: Some("https://login.example".to_string()),
            endpoint: Some("https://myaccount.dfs.core.windows.net".to_string()),
            ..Default::default()
        };
        let tokens = sas_tokens(&[("myaccount", "sv=1&sig=x")]);

        let matching = "abfss://myfs@myaccount.dfs.core.windows.net/f.parquet"
            .parse::<AzureStoragePath>()
            .unwrap();
        assert_eq!(
            azdls_effective_config(&config, &matching, &tokens).into_owned(),
            AzdlsConfig {
                account_name: Some("myaccount".to_string()),
                sas_token: Some("sv=1&sig=x".to_string()),
                endpoint: Some("https://myaccount.dfs.core.windows.net".to_string()),
                ..Default::default()
            }
        );

        let other = "abfss://myfs@other.dfs.core.windows.net/f.parquet"
            .parse::<AzureStoragePath>()
            .unwrap();
        assert_eq!(
            azdls_effective_config(&config, &other, &tokens).into_owned(),
            config
        );
    }

    #[test]
    fn test_azure_storage_path_parse() {
        let test_cases = vec![
            (
                "succeeds",
                "abfss://somefs@myaccount.dfs.core.windows.net/path/to/file.parquet",
                Some(AzureStoragePath {
                    scheme: AzureStorageScheme::Abfss,
                    filesystem: "somefs".to_string(),
                    account_name: "myaccount".to_string(),
                    endpoint_suffix: "core.windows.net".to_string(),
                    path: "/path/to/file.parquet".to_string(),
                }),
            ),
            (
                "unexpected scheme",
                "adls://somefs@myaccount.dfs.core.windows.net/path/to/file.parquet",
                None,
            ),
            (
                "no filesystem",
                "abfss://myaccount.dfs.core.windows.net/path/to/file.parquet",
                None,
            ),
            (
                "no account name",
                "abfs://myfs@dfs.core.windows.net/path/to/file.parquet",
                None,
            ),
        ];

        for (name, input, expected) in test_cases {
            let result = input.parse::<AzureStoragePath>();
            match expected {
                Some(expected_path) => {
                    assert!(result.is_ok(), "Test case {name} failed: {result:?}");
                    assert_eq!(result.unwrap(), expected_path, "Test case: {name}");
                }
                None => {
                    assert!(result.is_err(), "Test case {name} expected error.");
                }
            }
        }
    }

    #[test]
    fn test_azure_storage_path_endpoint() {
        let test_cases = vec![
            (
                "abfss uses https",
                AzureStoragePath {
                    scheme: AzureStorageScheme::Abfss,
                    filesystem: "myfs".to_string(),
                    account_name: "myaccount".to_string(),
                    endpoint_suffix: "core.windows.net".to_string(),
                    path: "/path/to/file.parquet".to_string(),
                },
                "https://myaccount.dfs.core.windows.net",
            ),
            (
                "abfs uses http",
                AzureStoragePath {
                    scheme: AzureStorageScheme::Abfs,
                    filesystem: "myfs".to_string(),
                    account_name: "myaccount".to_string(),
                    endpoint_suffix: "core.windows.net".to_string(),
                    path: "/path/to/file.parquet".to_string(),
                },
                "http://myaccount.dfs.core.windows.net",
            ),
            (
                "wasbs uses https and dfs",
                AzureStoragePath {
                    scheme: AzureStorageScheme::Abfss,
                    filesystem: "myfs".to_string(),
                    account_name: "myaccount".to_string(),
                    endpoint_suffix: "core.windows.net".to_string(),
                    path: "/path/to/file.parquet".to_string(),
                },
                "https://myaccount.dfs.core.windows.net",
            ),
        ];

        for (name, path, expected) in test_cases {
            let endpoint = path.as_endpoint();
            assert_eq!(endpoint, expected, "Test case: {name}");
        }
    }
}
