# Demo

**Web app.** `streamlit run streamlit_app.py` from the repository root. Upload a photograph to see the overlay, the mask, the crack area and the time. The file is at the root because the hosted app starts from there.

**Command line.** `python -m src.run_pipeline photo.jpg --output prediction.png` saves the mask and prints the measurement, the decision and the time of every stage.

**Failure case to show.** Image `032.jpg` from the dataset has the lowest test IoU (0.020).
