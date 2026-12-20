# Contributing

Bug reports, corrections and pull requests are welcome. This is a research project with known problems, so check
[KNOWN_ISSUES.md](KNOWN_ISSUES.md) before starting.

## Reporting issues

[Open an issue](https://github.com/Graph-Theory-Labs/AvalancheStudy/issues) and include:

- The command you ran, or the page's address with its parameters, and the version or commit
- For the page, your browser, operating system and GPU
- What you expected, what happened, and the full output or a screenshot

For errors in the method or documentation, give the file and line, and a paper or other source that shows the correct value.

## Development setup

```bash
uv sync
uv run pytest
cd app && npm ci && npm run build
```

CI has no GPU and skips the browser checks. If you change the solver, the terrain code or the page, run them on a machine that
has one:

```bash
cd app
npx playwright install chromium
node checks/check.mjs && node checks/ground.mjs && node checks/no_cloud.mjs
```

## Pull requests

- **The two solvers change together.** A change to `src/avalanche/flow.py` needs the same change in `app/src/solver.wgsl`, and
  `checks/check.mjs` must still pass.
- **Changes to the results** need the stored runs made again with `avalanche release-areas`, `avalanche atlas` and
  `avalanche export`, and the tables in `docs/results.md` updated.
- **Python code** is formatted with `uvx ruff format`.
- **Third-party code** must be compatible with the MIT License. State its source and license.
- **Third-party data** needs its terms added to `docs/data.md` and `app/public/about.txt`.

## License

By contributing, you agree to license code under the [MIT License](LICENSE) and changes to `docs/` under
[CC BY 4.0](docs/LICENSE.md).
