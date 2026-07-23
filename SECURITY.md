# Security Policy

## Supported Versions

| Version | Supported          |
| ------- | ------------------ |
| 2.0.x   | :white_check_mark: |
| < 2.0.0 | :x:                |

## Reporting a Vulnerability

We take the security of **SalesVision AI** seriously. If you discover a security vulnerability, please do NOT open a public issue.

Instead, please send an email to `security@company.com` detailing:
1. Type of vulnerability (e.g. path traversal, SQL injection, unsafe deserialization).
2. Step-by-step instructions to reproduce the issue.
3. Affected endpoints or modules.

We will acknowledge receipt within 48 hours and work to patch the vulnerability promptly.

## Security Practices Applied
- **Input Validation**: All incoming REST API payloads are validated via Pydantic v2 schemas (`api/schemas.py`).
- **Security Headers**: API responses include `X-Content-Type-Options`, `X-Frame-Options`, and `X-XSS-Protection` headers.
- **Serialization Safety**: Joblib artifact loading is strictly restricted to trusted model paths in `saved_models/`.
- **Secret Management**: API keys and environment variables are specified in `.env` and excluded from version control.
