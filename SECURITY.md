# Security policy

## Reporting a vulnerability

Use GitHub's **private vulnerability reporting** feature for this repository when available. If it is not enabled, contact the repository owner through the non-public method on their GitHub profile. Do not disclose credentials, private datasets, exploit details, or personal information in a public issue.

Include the affected commit/version, reproduction steps, impact, and a minimal safe proof of concept. A maintainer should acknowledge the report before coordinating a fix and disclosure timeline.

## Data and secret incidents

If private data or credentials are accidentally committed, rotate/revoke affected credentials immediately. Removing a file in a later commit does not erase Git history or copies. Notify the maintainers privately and follow the relevant organization's incident process.

## Scope notes

- The offline retriever and test double do not execute model-generated code.
- Hugging Face configurations set `trust_remote_code=false`; enabling it executes third-party repository code and requires separate review.
- Model outputs are untrusted text. Do not connect them to device control, shell commands, or other side effects without independent validation.
- Training and inference may download third-party assets. Pin revisions and review licenses/security before production use.
- This research toolkit has no production authentication or multi-tenant isolation.
