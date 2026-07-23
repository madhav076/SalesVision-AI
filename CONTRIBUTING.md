# Contributing to SalesVision AI

Thank you for your interest in contributing to the **SalesVision AI** platform! We welcome contributions from data scientists, machine learning engineers, and software developers.

## How to Contribute

### 1. Reporting Bugs
- Open a GitHub Issue detailing the steps to reproduce the bug, expected behavior, and system environment details.

### 2. Suggesting Features
- Open a GitHub Issue with the label `enhancement` describing the proposed feature and rationale.

### 3. Submitting Pull Requests
1. Fork the repository and create a feature branch (`git checkout -b feature/amazing-feature`).
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Run the test suite to ensure all tests pass:
   ```bash
   python -m pytest tests/ -v
   ```
4. Ensure your code complies with PEP8 and includes type hints:
   ```bash
   black src/ api/ app/ tests/
   isort src/ api/ app/ tests/
   ```
5. Commit your changes (`git commit -m 'Add amazing feature'`).
6. Push to the branch (`git push origin feature/amazing-feature`).
7. Open a Pull Request against the `main` branch.

## Code Style & Guidelines
- Follow **PEP8** standards.
- Use explicit type annotations for all function parameters and return values.
- Include clear docstrings for all classes and functions.
- Maintain full zero-data-leakage principles in feature engineering transformers.
