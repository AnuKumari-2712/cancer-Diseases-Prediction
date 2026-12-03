# Contributing to HistopathAI

Thank you for your interest in improving HistopathAI!

## Development Guidelines
1. **Patient-Level Isolation**: Never split BreaKHis (or any histopathology dataset) at the image level. All splits and CV folds must group by `patient_id`.
2. **Validation-Only Selection**: Hyperparameters, model selection, and decision thresholds must be determined strictly on validation folds—never on the held-out test set.
3. **No Fabricated Metrics**: All reported metrics must be generated from real evaluation runs and stored in `models/results.json` or `models/experiments.json`.
4. **Tests**: Run all suites before opening a pull request:
   - `python -m unittest tests/test_system.py tests/test_evaluation.py -v`
   - `python -m pytest tests/test_fastapi.py -v`
   - `cd backend && npm test`
   - `cd frontend && npm run build`
5. **Commits**: Use conventional commits (`feat:`, `fix:`, `docs:`, `test:`, `chore:`).
