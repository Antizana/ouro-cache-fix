# Publishing to PyPI

## ✅ Prerequisites

The package is fully prepared. You only need:

1. PyPI account: <https://pypi.org/account/register/>
2. TestPyPI account (optional, for testing): <https://test.pypi.org/account/register/>

## 📋 Package Structure (✅ Complete)

```
ouro-cache-fix/
├── pyproject.toml              ✅ Package configuration (single source)
├── LICENSE                     ✅ MIT License
├── README.md                   ✅ Complete documentation
├── CHANGELOG.md                ✅ Version history
├── MANIFEST.in                 ✅ Files to include
├── .codecov.yml                ✅ Coverage configuration
├── .github/workflows/          ✅ CI/CD pipelines
├── ouro_cache_fix/
│   ├── __init__.py             ✅ Package init with dynamic version
│   ├── py.typed                ✅ Type checking marker
│   └── universal_transformer_cache.py  ✅ Implementation
├── tests/
│   └── test_cache.py           ✅ 24 unit tests (98% coverage)
└── examples/
    └── basic_usage.py          ✅ Usage example
```

## 🤖 Automated Publishing (Recommended)

The project has GitHub Actions set up for automatic PyPI publishing:

### Setup (One-time):

1. **Get PyPI API Token:**
   - Go to https://pypi.org/manage/account/token/
   - Create new token with scope: "Entire account"
   - Copy the token (starts with `pypi-`)

2. **Add token to GitHub:**
   - Go to: `Settings → Secrets and variables → Actions`
   - Click "New repository secret"
   - Name: `PYPI_API_TOKEN`
   - Value: Paste your token

3. **Create a release:**
   ```bash
   git tag v0.1.0
   git push origin v0.1.0
   ```

4. **Create GitHub Release:**
   - Go to: `https://github.com/YOUR_USERNAME/ouro-cache-fix/releases`
   - Click "Create a new release"
   - Choose tag: `v0.1.0`
   - Title: `v0.1.0 - Initial Release`
   - Description: Copy highlights from CHANGELOG.md
   - Click "Publish release"

5. **GitHub Actions will automatically:**
   - Build the package
   - Run all tests
   - Publish to PyPI

✅ **That's it!** Your package is now on PyPI.

---

## 🛠️ Manual Publishing (Alternative)

If you prefer manual control:

### 1. Install build tools

```bash
pip install build twine
```

### 2. Update version

Version is managed in a single place: `pyproject.toml:7`

```toml
version = "0.1.0"  # Update this
```

The `__init__.py` reads it automatically via `importlib.metadata`.

### 3. Run tests

```bash
pytest tests/ -v --cov=ouro_cache_fix
```

Should show: `24 passed` with `98%` coverage

### 4. Build the package

```bash
# Clean previous builds
rm -rf build/ dist/ *.egg-info

# Build
python -m build
```

Creates:
```
dist/
├── ouro_cache_fix-0.1.0-py3-none-any.whl
└── ouro_cache_fix-0.1.0.tar.gz
```

### 5. (Optional) Test on TestPyPI

```bash
twine upload --repository testpypi dist/*
```

Then test install:
```bash
pip install --index-url https://test.pypi.org/simple/ ouro-cache-fix
```

### 6. Publish to PyPI

```bash
twine upload dist/*
```

Or with token:
```bash
twine upload dist/* -u __token__ -p pypi-YOUR_TOKEN_HERE
```

### 7. Verify

Visit: https://pypi.org/project/ouro-cache-fix/

### 8. Test installation

```bash
pip install ouro-cache-fix

python -c "from ouro_cache_fix import UniversalTransformerCache; print('✅ Success')"
```

## 🔄 Releasing Updates

For new versions:

1. **Update CHANGELOG.md**
   - Move "Unreleased" items to new version section
   - Add release date

2. **Update version in `pyproject.toml`**
   ```toml
   version = "0.2.0"  # Only place to change
   ```

3. **Commit and tag**
   ```bash
   git add CHANGELOG.md pyproject.toml
   git commit -m "Release v0.2.0"
   git tag v0.2.0
   git push origin main --tags
   ```

4. **Create GitHub Release** (triggers auto-publish)

   Or manually:
   ```bash
   rm -rf dist/
   python -m build
   twine upload dist/*
   ```

## 📝 Semantic Versioning

- **0.1.0** → Initial release (current)
- **0.1.1** → Bug fixes only
- **0.2.0** → New features (backward compatible)
- **1.0.0** → Stable release

## 🐛 Troubleshooting

### Error: "The user isn't allowed to upload to project"

The name is already taken. Options:
1. Choose a different package name in `pyproject.toml`
2. Contact the current owner

### Error: "Invalid distribution filename"

Ensure the name has no spaces or special characters.
Use: `ouro-cache-fix` (hyphens), not `ouro_cache_fix` (underscores)

### Tests failing

```bash
# Install test dependencies
pip install -e ".[dev]"

# Run with verbose output
pytest tests/ -v --tb=short
```

### Build errors

```bash
# Check for setuptools warnings
python -m build --wheel 2>&1 | grep -i warning

# Verify pyproject.toml syntax
python -c "import tomli; tomli.load(open('pyproject.toml', 'rb'))"
```

## ✅ Pre-release Checklist

Before publishing, verify:

- [ ] Version updated in `pyproject.toml`
- [ ] CHANGELOG.md updated
- [ ] All tests pass (`pytest tests/`)
- [ ] Type checking passes (`mypy ouro_cache_fix/`)
- [ ] Code quality passes (`black --check .` and `flake8`)
- [ ] README is clear with examples
- [ ] LICENSE included
- [ ] Build works without errors
- [ ] (Optional) Tested on TestPyPI first

## 🎉 After Publishing

1. **Verify on PyPI:**
   - Check package page: https://pypi.org/project/ouro-cache-fix/
   - Test install: `pip install ouro-cache-fix`

2. **Update repository badges** (if needed):
   - PyPI version badge should update automatically
   - CI badges should be green

3. **Announce:**
   - Post on HuggingFace Discussions
   - Share on social media (Twitter/LinkedIn)
   - Post on Reddit (r/MachineLearning, r/LocalLLaMA)

## 📞 Resources

- PyPI Documentation: https://packaging.python.org/
- Twine Documentation: https://twine.readthedocs.io/
- Python Packaging Guide: https://packaging.python.org/tutorials/packaging-projects/
- PEP 517 (Build System): https://peps.python.org/pep-0517/
- PEP 621 (Project Metadata): https://peps.python.org/pep-0621/

---

**Need help?** Open an issue on GitHub or contact the maintainer.
