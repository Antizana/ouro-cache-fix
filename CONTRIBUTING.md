# Contributing to Ouro Cache Fix

Thank you for your interest in contributing! 🎉

## Development Setup

1. **Clone the repository:**

  ```bash
  git clone https://github.com/Antizana/ouro-cache-fix.git
  cd ouro-cache-fix
  ```

2. **Create a virtual environment:**

  ```bash
  python -m venv venv
  source venv/bin/activate  # On Windows: venv\Scripts\activate
  ```

3. **Install in development mode:**

  ```bash
  pip install -e ".[dev]"
  ```

## Running Tests

```bash
# Run all tests
pytest tests/

# Run with coverage
pytest tests/ --cov=ouro_cache_fix

# Run specific test
pytest tests/test_cache.py::test_cache_initialization -v
```

## Code Style

We use:

- **Black** for formatting
- **Flake8** for linting

```bash
# Format code
black ouro_cache_fix/ tests/

# Check linting
flake8 ouro_cache_fix/ tests/
```

## Pull Request Process

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Make your changes
4. Add tests for new functionality
5. Ensure all tests pass
6. Format code with Black
7. Commit changes (`git commit -m 'Add amazing feature'`)
8. Push to branch (`git push origin feature/amazing-feature`)
9. Open a Pull Request

## Pull Request Guidelines

- Include tests for new features
- Update documentation as needed
- Follow existing code style
- Keep commits atomic and well-described
- Reference related issues

## Reporting Bugs

Open an issue with:

- Clear title and description
- Steps to reproduce
- Expected vs actual behavior
- Python version and OS
- Relevant logs/error messages

## Suggesting Features

Open an issue with:

- Clear description of the feature
- Use cases and benefits
- Possible implementation approach

## Questions?

Feel free to open an issue for questions or discussions!

## Code of Conduct

Be respectful, inclusive, and constructive.

## License

By contributing, you agree that your contributions will be licensed under the MIT License.
