# Releasing

Publishing a GitHub release archives the repository on Zenodo, which gives it a DOI.

## Once, before the first release

Sign in to Zenodo with GitHub, open its [GitHub page](https://zenodo.org/account/settings/github/) and switch this repository on. Only releases made after that get a DOI.

## Each release

1. Set `version` in `pyproject.toml` and merge it.
2. Publish a GitHub release on `main`, tagged `v` plus that version, such as `v0.1`.

After the first release, add the DOI that covers all versions to `README.md` and `CITATION.cff`. It does not change between releases.

`.zenodo.json` sets the title, authors and description of the Zenodo record. Zenodo uses it instead of `CITATION.cff`.
