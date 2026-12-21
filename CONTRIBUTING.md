# Contributing

## Set up

Python 3.12 or 3.13.

```
pip install -r requirements.txt
pip install ruff==0.17.8
```

## Make a change

1. Update `main`, then create a branch: `git checkout -b feature/short-name`.
2. Keep each pull request to one topic, small enough to review in one sitting.
3. Run `ruff check src` and rerun the scripts your change affects.
4. Commit with a prefix: `feat:`, `fix:`, `docs:` or `chore:`.
5. Push the branch and open a pull request into `main`. Fill in the template.
6. Merge once the lint and reproduce checks pass, then delete the branch.

## Data

The raw export is committed at `data/fremont_bridge_hourly.csv`, so results do not change when the
portal updates. If you replace it, rerun every script and update the numbers in the reports.
