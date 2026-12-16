# Live demo and local run

## Deployed Streamlit application

The interactive browser demo is implemented in the repository-root file
`streamlit_app.py`. It accepts a concrete-surface image upload and displays
the resized input, prediction overlay, binary mask, crack-pixel count,
estimated crack-area percentage, and processing time. The mask can be
downloaded as a PNG.

Open the deployed application:

https://concrete-crack-segmentation-cfonrfy9zvjmbnncc4aofq.streamlit.app

The app runs the frozen classical Pipeline B configuration (median kernel 7,
adaptive block size 31, C = 5, maximum image side 1024 px). It does not train a
model or tune parameters. Its crack-area percentage is an image-pixel estimate,
not a physical crack-width or structural-safety measurement. Predictions
should be reviewed by a qualified person.

## Run the Streamlit app locally

From the repository root, create and activate a Python 3.11 virtual environment,
then install the pinned dependencies:

```bash
python -m venv .venv
```

Windows:

```powershell
.venv\\Scripts\\activate
```

macOS/Linux:

```bash
source .venv/bin/activate
```

Install and launch:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run streamlit_app.py
```

## Command-line alternative

For a single-image run without the web interface, use the modular CLI from the
repository root:

```bash
python -m src.run_pipeline path/to/concrete_image.jpg --output prediction.png
```

The CLI reads `configs/final_config.json` by default. To compare the other
implemented pipelines without changing the frozen configuration:

```bash
python -m src.run_pipeline path/to/concrete_image.jpg --pipeline A --output prediction_A.png
python -m src.run_pipeline path/to/concrete_image.jpg --pipeline C --output prediction_C.png
```

The command reports the pipeline name, output path, crack-pixel count,
crack-area percentage, and measured stage times. The CLI and Streamlit app
are separate entry points; the deployed interactive demo is Streamlit.
