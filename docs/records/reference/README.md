# Schema reference

Self-contained HTML reference for the 15 JSON Schemas of the AI-BOM assessment record machine pack (`provenancebench/records/schemas/`), skinned with `../rhds/rhds-skin.css`. Open `index.html` in a browser.

Regenerate from the repository root:

```
uv run --with json-schema-for-humans generate-schema-doc --config template_name=js_offline --config minimal=true provenancebench/records/schemas docs/records/reference/
uv run python scripts/rhds_skin.py
```

`index.html` in this directory is hand-written; the generator does not produce it. `rhds_skin.py` re-wraps it in the shared layout on every run, so it survives regeneration.
