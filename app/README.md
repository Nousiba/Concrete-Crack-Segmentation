# Streamlit application

The implementation is available in `streamlit_app.py` at the repository
root because the existing Streamlit Cloud deployment is configured to launch
that path. The package entry point `app/streamlit_app.py` delegates to the
same `main()` function for local use.

Run from the repository root:

```bash
streamlit run streamlit_app.py
```

Or use the package entry point:

```bash
streamlit run app/streamlit_app.py
```

The app uses the frozen Pipeline B configuration and does not save uploaded
images. Do not change the deployed entry point without also updating the
Streamlit Cloud app settings.
