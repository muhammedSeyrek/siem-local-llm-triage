# Annotation guideline

**Version 1 — 2026-12-23**

## What you are deciding

For each alert: **did an attacker cause it?**

You are not judging whether the alert is interesting, whether it is severe, or
whether a SOC should act on it. Only whether the activity that produced it was
part of the simulated attack.

Each alert gets exactly one of three labels.

| Label | Meaning |
|---|---|
| `attack` | The activity that produced this alert was part of the attack. |
| `benign` | The activity was normal operation or simulated user behaviour. |
| `ambiguous` | The evidence in the alert does not let you decide either way. |

`ambiguous` is a real answer, not a way out. It is the correct label whenever the
alert alone cannot distinguish attacker activity from normal activity. Using it
honestly is what makes the agreement measurement meaningful; forcing a guess
instead is what makes it meaningless.

## What you will and will not see

You see the detector's own fields: the rule description or signature, the rule
level, the host, the agent address, the log location, the timestamp, and the raw
log line.

You will **not** see whether the alert falls inside a known attack window. That
information exists, and it is deliberately withheld: if you saw it, your labels
would mostly reproduce it, and the agreement figure would measure nothing. The
same applies to the other annotators' labels, which you must not discuss until
all annotation rounds are finished and recorded.

## The data

Alerts come from eight independently executed runs of the same multi-step attack
against a simulated enterprise network, recorded by Wazuh (host and rule based)
and Suricata (network based). Each run contains several days of simulated normal
user activity with the attack occupying a few hours somewhere inside it.

The attack proceeds through these phases, though the order and parameters vary
between runs:

`network_scans`, `service_scans`, `dirb` (web directory brute force),
`wpscan` (WordPress enumeration), `webshell` (upload and command execution),
`cracking` (credential brute force), `reverse_shell`,
`privilege_escalation`, `service_stop`, `dnsteal` (DNS exfiltration).

Normal activity that runs throughout, and which is **not** attack activity:
mail delivery and IMAP logins, software and antivirus signature updates,
scheduled jobs, web browsing of the intranet site, VPN connections by staff,
and system logging.

## How to decide

Work through these in order and stop at the first that applies.

**1. Does the raw log line contain direct evidence of attacker tooling?**
A scanner's user agent, a known exploitation path, a shell command in a URL, a
request for a file that only an attacker would ask for. If yes: `attack`.

**2. Does it describe routine automated operation?**
Antivirus or package updates, log rotation, cron, service start and stop at boot,
successful mail delivery. If yes: `benign`.

**3. Is it a failure or anomaly that normal use also produces?**
A single failed login, a 404 for a missing asset, a TLS handshake problem, a
"first time seen" anomaly alert. These occur constantly in normal operation and
also during the attack. Unless the line itself carries attacker evidence, this is
`ambiguous`.

**4. Is it a volume or correlation alert?**
"Multiple failures from same source", "multiple alerts for same id". Judge it on
the source address and what the underlying events are. If the source is a host
that elsewhere in this alert shows attacker tooling, `attack`. Otherwise
`ambiguous`.

**5. Still undecided?** `ambiguous`.

## Worked examples

**`attack`**
```
172.19.131.174 - - [24/Jan/2022:03:57:01 +0000] "GET /nmaplowercheck1642996621
HTTP/1.1" 404 360 "-" "Mozilla/5.0 (compatible; Nmap Scripting Engine; ...)"
```
The user agent names the scanner and the path is one Nmap generates. Direct
evidence, rule 1.

**`benign`**
```
Jan 21 00:02:27 mail freshclam[31104]: ClamAV update process started
```
Scheduled antivirus signature update. Rule 2.

**`ambiguous`**
```
Dovecot Authentication Success. (rule level 3)
```
Staff log into mail all day; the attacker also used valid credentials after
cracking them. The alert alone does not separate the two. Rule 3.

**`ambiguous`**
```
SURICATA TLS invalid record/traffic
```
Occurs throughout the simulation, inside and outside attack phases. Rule 3.

**`attack`**
```
Web server 400 error code. (rule level 5)
10.143.2.91 - - [...] "GET /wp-content/plugins/../../../etc/passwd HTTP/1.1" 404
```
A traversal attempt in the path is attacker evidence even though 404s are
otherwise routine. Rule 1.

**`ambiguous`**
```
Web server 400 error code. (rule level 5)
10.143.2.91 - - [...] "GET /favicon.ico HTTP/1.1" 404 209
```
Same rule, same status, no attacker evidence in the line. A browser asking for a
missing icon looks exactly like this. Rule 3.

Note that the last two examples share a rule and a rule description. **Label the
line, not the rule.** This matters: one Wazuh rule, "Web server 400 error code",
produces roughly nine tenths of all alerts raised during the attack phases, and
whether a given instance is attacker traffic is decided entirely by the request
it carries.

## Practical notes

- Work in one sitting per block of 100 if you can, and take a break between
  blocks. Fatigue shows up as drift toward whichever label you used last.
- Do not look anything up about which run you are annotating.
- If a line is truncated or unreadable, label it `ambiguous` and note why.
- Record a short reason for every `attack` label. One phrase is enough
  ("nmap user agent", "traversal in path"). These are what the adjudication
  session uses when two annotators disagree.

## Agreement and adjudication

Each annotator labels the same alerts independently. Cohen's kappa is computed
for two annotators, Fleiss' kappa for three or more.

**If kappa is below 0.6 the guideline is at fault, not the annotators.** The
procedure is then to find the disagreement classes, rewrite the rules that caused
them, record the change in the version history below, and annotate a fresh sample.
Do not adjudicate a low-kappa round into a final answer.

Once kappa is at or above 0.6, disagreements are resolved in a joint session and
written to `adjudicated.csv`. The agreement statistics go to `agreement.json`
before adjudication, so the reported figure is the one measured on independent
labels.

## Version history

| Version | Date | Change |
|---|---|---|
| 1 | 2026-12-23 | Initial guideline |
