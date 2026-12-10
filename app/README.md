# Live demo

The project provides a clean command-line demo through the single pipeline entry
point. It accepts a raw image, runs the frozen configuration and writes a binary
prediction mask plus a crack-pixel measurement.

From the repository root:

```bash
python -m src.run_pipeline path/to/concrete_image.jpg --output prediction.png
```

The selected configuration is read from `configs/final_config.json`. To compare
another implemented pipeline without changing the frozen configuration:

```bash
python -m src.run_pipeline path/to/concrete_image.jpg --pipeline A --output prediction_A.png
python -m src.run_pipeline path/to/concrete_image.jpg --pipeline C --output prediction_C.png
```

The command prints the pipeline name, output path, crack-pixel count,
crack-area percentage, and measured time for each pipeline stage. Open the saved PNG beside the input image during the live
demo. This is the command-line demo option permitted by the project specification;
it does not require a new web framework or paid service.
