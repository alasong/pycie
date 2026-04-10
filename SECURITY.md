# Security Policy

## Supported Versions

| Version | Supported          |
| ------- | ------------------ |
| 0.1.x   | :white_check_mark: |

## Reporting a Vulnerability

We take the security of PyCIE seriously. If you believe you have found a security vulnerability, please report it to us as described below.

**Please do NOT report security vulnerabilities through public GitHub issues.**

Instead, please report them via [GitHub Security Advisories](https://github.com/song/pycie/security/advisories/new).

You should receive a response within 48 hours. If for some reason you do not, please follow up via email to ensure we received your original message.

Please include the following information:
- Type of issue
- Full paths of source file(s) related to the manifestation of the issue
- The location of the affected source code
- Any special configuration required to reproduce the issue
- Step-by-step instructions to reproduce the issue

## Security Best Practices

When using PyCIE:
- Validate all input data before passing to causal discovery algorithms
- Be aware that PC algorithm results depend on statistical assumptions; validate with domain knowledge
- Do not use model outputs for production decisions without proper validation
- Review third-party dependency licenses before commercial use
