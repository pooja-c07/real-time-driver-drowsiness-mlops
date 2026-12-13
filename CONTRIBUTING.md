# Contributing

Contributions, bug reports, and documentation improvements are welcome.

## Development Setup

1. Create and activate a virtual environment (Python 3.10–3.13).
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Run the model health check and unit tests before opening a pull request:
   ```bash
   python main.py --check
   pytest
   ruff check src tests
   ```

## Guidelines

- Do not commit personal data (`drivers.json`, `session_*.csv`), raw datasets (`data/`, `dataset/`), or secrets.
- Keep detection thresholds and model behavior consistent unless explicitly discussed.
- Add unit tests under `tests/` for any new feature-extraction or scoring logic.
