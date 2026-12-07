use std::collections::HashSet;

use super::{
    Action,
    args::{Args, Flag, number},
    help,
};
use crate::config::{Job, Plan, PsConfig};

pub(super) fn parse(mut args: Args) -> Result<Action, String> {
    let mut config = PsConfig::default();
    let mut dry_run = false;
    let mut seen = HashSet::new();

    while let Some(argument) = args.next() {
        let Some(flag) = Flag::parse(&argument) else {
            if !seen.insert("port") {
                return Err("ps port specified twice".into());
            }
            let text = argument
                .into_string()
                .map_err(|_| "ps port must be a UTF-8 port number (1..65535)")?;
            config.port = Some(
                u16::try_from(number(&text, "--port", false)?)
                    .map_err(|_| "port must be between 1 and 65535")?,
            );
            continue;
        };
        let name = match flag.name.as_str() {
            "-h" | "--help" | "--help-all" => {
                flag.switch()?;
                return Ok(Action::Help(help::PS));
            }
            "--host" => "host",
            "--port" => "port",
            "--api-key" => "api-key",
            "--dry-run" => "dry-run",
            _ => {
                return Err(format!("unknown ps option '{}'; run `lma h p`", flag.name));
            }
        };
        if name != "dry-run" && !seen.insert(name) {
            return Err(format!("ps {name} specified twice"));
        }
        match name {
            "host" => {
                let host = args.text(&flag)?;
                if host.chars().any(char::is_whitespace) {
                    return Err("ps host cannot contain whitespace".into());
                }
                config.host = Some(host);
            }
            "port" => {
                config.port = Some(
                    u16::try_from(number(&args.text(&flag)?, "--port", false)?)
                        .map_err(|_| "port must be between 1 and 65535")?,
                );
            }
            "api-key" => {
                let key = args.text(&flag)?;
                if key.chars().any(char::is_whitespace) {
                    return Err("API key cannot contain whitespace".into());
                }
                config.api_key = Some(key);
            }
            "dry-run" => {
                flag.switch()?;
                dry_run = true;
            }
            _ => unreachable!(),
        }
    }

    Ok(Action::Run(Box::new(Plan {
        job: Job::Ps(config),
        dry_run,
        json: false,
    })))
}

#[cfg(test)]
mod tests {
    use crate::{cli::tests::plan, config::Job};

    #[test]
    fn ps_supports_root_and_nss_syntax() {
        for argv in [vec!["p", "-d"], vec!["nss", "ps", "--dry-run"]] {
            let parsed = plan(&argv);
            assert!(parsed.dry_run);
            let Job::Ps(config) = parsed.job else {
                panic!()
            };
            assert_eq!(config.host, None);
            assert_eq!(config.port, None);
            assert_eq!(config.api_key, None);
        }

        for argv in [
            vec!["p", "11438", "-ht", "localhost", "-a", "secret"],
            vec!["p", "-p=11438", "-ht=localhost", "-a=secret"],
            vec![
                "nss",
                "ps",
                "--port=11438",
                "--host=localhost",
                "--api-key=secret",
            ],
            vec!["nss", "processes", "11438", "--host", "localhost", "--api-key", "secret"],
        ] {
            let Job::Ps(config) = plan(&argv).job else {
                panic!()
            };
            assert_eq!(config.port, Some(11438));
            assert_eq!(config.host.as_deref(), Some("localhost"));
            assert_eq!(config.api_key.as_deref(), Some("secret"));
        }
    }

    #[test]
    fn ps_rejects_duplicate_and_invalid_values() {
        use crate::cli::parse;
        use std::ffi::OsString;
        for argv in [
            vec!["p", "8080", "-p", "8080"],
            vec!["p", "0"],
            vec!["p", "-ht", "bad host"],
            vec!["p", "-a", "bad key"],
        ] {
            assert!(parse(argv.into_iter().map(OsString::from)).is_err());
        }
    }
}
