use std::collections::HashSet;

use super::{
    Action, Command,
    args::{Args, Flag, number},
    help,
};
use crate::config::{Job, Plan, ServerControlConfig};

pub(super) fn parse(mut args: Args, command: Command) -> Result<Action, String> {
    let is_kill = matches!(command, Command::Kill);
    let label = if is_kill { "kill" } else { "restart" };
    let short_help = if is_kill { "lma h k" } else { "lma h r" };
    let help_text = if is_kill { help::KILL } else { help::RESTART };

    let mut config = ServerControlConfig::default();
    let mut dry_run = false;
    let mut seen = HashSet::new();

    while let Some(argument) = args.next() {
        let Some(flag) = Flag::parse(&argument) else {
            if !seen.insert("port") {
                return Err(format!("{label} port specified twice"));
            }
            let text = argument
                .into_string()
                .map_err(|_| format!("{label} port must be a UTF-8 port number (1..65535)"))?;
            config.port = Some(
                u16::try_from(number(&text, "--port", false)?)
                    .map_err(|_| "port must be between 1 and 65535")?,
            );
            continue;
        };
        let name = match flag.name.as_str() {
            "-h" | "--help" | "--help-all" => {
                flag.switch()?;
                return Ok(Action::Help(help_text));
            }
            "--port" => "port",
            "--pid" => "pid",
            "--all" => "all",
            "--force" => "force",
            "--dry-run" => "dry-run",
            _ => {
                return Err(format!(
                    "unknown {label} option '{}'; run `{short_help}`",
                    flag.name
                ));
            }
        };
        if name != "dry-run" && !seen.insert(name) {
            return Err(format!("{label} {name} specified twice"));
        }
        match name {
            "port" => {
                config.port = Some(
                    u16::try_from(number(&args.text(&flag)?, "--port", false)?)
                        .map_err(|_| "port must be between 1 and 65535")?,
                );
            }
            "pid" => {
                let raw = u32::try_from(number(&args.text(&flag)?, "--pid", false)?)
                    .map_err(|_| "pid must be a positive 32-bit integer")?;
                if raw == 0 {
                    return Err("pid must be a positive integer".into());
                }
                config.pid = Some(raw);
            }
            "all" => {
                flag.switch()?;
                config.all = true;
            }
            "force" => {
                flag.switch()?;
                config.force = true;
            }
            "dry-run" => {
                flag.switch()?;
                dry_run = true;
            }
            _ => unreachable!(),
        }
    }

    if config.all && (config.port.is_some() || config.pid.is_some()) {
        return Err(format!(
            "{label} --all cannot be combined with --port or --pid"
        ));
    }
    if config.port.is_some() && config.pid.is_some() {
        return Err(format!("{label} cannot combine --port and --pid"));
    }

    let job = if is_kill {
        Job::Kill(config)
    } else {
        Job::Restart(config)
    };
    Ok(Action::Run(Box::new(Plan {
        job,
        dry_run,
        json: false,
    })))
}

#[cfg(test)]
mod tests {
    use crate::{cli::tests::plan, config::Job};

    #[test]
    fn kill_and_restart_support_root_and_nss_syntax() {
        for argv in [
            vec!["k", "11438", "-f", "-d"],
            vec!["k", "-pt", "11438", "-f", "-d"],
            vec!["nss", "kill", "--port", "11438", "--force", "--dry-run"],
        ] {
            let parsed = plan(&argv);
            assert!(parsed.dry_run);
            let Job::Kill(config) = parsed.job else {
                panic!()
            };
            assert_eq!(config.port, Some(11438));
            assert_eq!(config.pid, None);
            assert!(!config.all);
            assert!(config.force);
        }

        for argv in [
            vec!["r", "-a", "-d"],
            vec!["nss", "restart", "--all", "--dry-run"],
        ] {
            let parsed = plan(&argv);
            assert!(parsed.dry_run);
            let Job::Restart(config) = parsed.job else {
                panic!()
            };
            assert!(config.all);
            assert_eq!(config.port, None);
            assert_eq!(config.pid, None);
        }

        let by_pid = plan(&["r", "-pd", "43379"]);
        let Job::Restart(config) = by_pid.job else {
            panic!()
        };
        assert_eq!(config.pid, Some(43379));
    }

    #[test]
    fn kill_and_restart_reject_conflicting_selectors() {
        use crate::cli::parse;
        use std::ffi::OsString;
        for argv in [
            vec!["k", "-a", "-pt", "8080"],
            vec!["r", "-pt", "8080", "-pd", "123"],
            vec!["k", "8080", "-pt", "8080"],
            vec!["k", "0"],
            vec!["r", "-pd", "0"],
        ] {
            assert!(parse(argv.into_iter().map(OsString::from)).is_err());
        }
    }
}
