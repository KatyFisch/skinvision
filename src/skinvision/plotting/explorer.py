"""Interactive image explorer for the skin lesion dataset."""

from pathlib import Path

import ipywidgets as widgets
import pandas as pd
from IPython.display import clear_output, display
from PIL import Image

DIAGNOSES = ["AKIEC", "BCC", "BEN_OTH", "BKL", "DF", "INF", "MAL_OTH", "MEL", "NV", "SCCKA", "VASC"]


def explore_images(df: pd.DataFrame, data_dir: Path) -> None:
    """
    Show an interactive grid of lesion images in a notebook.

    Filters:
        dataset
        age
        sex
        skin_tone_class
        diagnosis_confirm_type

    Additionally, select one of the 11 diagnoses.
    Only images with the selected diagnosis == 1 are shown.
    Relative image paths are resolved against `data_dir`.
    """

    # Create dropdown options, including an "All" option
    def get_options(column):
        values = df[column].dropna().unique().tolist()
        values = sorted(values, key=str)
        return [("All", None)] + [(str(v), v) for v in values]

    # Filters
    dataset = widgets.Dropdown(options=get_options("dataset"), description="Dataset:")
    age = widgets.Dropdown(options=get_options("age"), description="Age:")
    sex = widgets.Dropdown(options=get_options("sex"), description="Sex:")
    skin_tone = widgets.Dropdown(options=get_options("skin_tone_class"), description="Skin tone:")
    confirm_type = widgets.Dropdown(options=get_options("diagnosis_confirm_type"), description="Confirm type:")
    diagnosis = widgets.Dropdown(options=DIAGNOSES, value="MEL", description="Diagnosis:")
    n_images = widgets.IntSlider(value=10, min=1, max=50, step=1, description="Images:")

    # Output area
    output = widgets.Output()

    def update_images(*args):

        with output:
            clear_output(wait=True)

            filtered = df.copy()

            # Apply filters
            filters = {
                "dataset": dataset.value,
                "age": age.value,
                "sex": sex.value,
                "skin_tone_class": skin_tone.value,
                "diagnosis_confirm_type": confirm_type.value,
            }

            for column, value in filters.items():
                if value is not None:
                    filtered = filtered[filtered[column] == value]

            # Filter by selected diagnosis
            filtered = filtered[filtered[diagnosis.value] == 1]

            print(f"Matching images: {len(filtered)}")

            if filtered.empty:
                print("No images match the selected filters.")
                return

            # Randomly sample images
            sample = filtered.sample(n=min(n_images.value, len(filtered)))

            image_widgets = []

            for _, row in sample.iterrows():
                img_path = Path(row["path"])

                if not img_path.is_absolute():
                    img_path = Path(data_dir) / img_path

                if img_path.exists():
                    img = Image.open(img_path)
                    img.thumbnail((150, 150))

                    image_widgets.append(
                        widgets.VBox(
                            [
                                widgets.HTML(f"<b>{row['image_id']}</b><br>{row['dataset']} | Age: {row['age']}"),
                                widgets.Image(value=img.convert("RGB")._repr_png_(), format="png", width=150, height=150),
                            ]
                        )
                    )

                else:
                    image_widgets.append(widgets.HTML(f"Image not found: {img_path}"))

            # Arrange in rows of five
            grid = widgets.GridBox(image_widgets, layout=widgets.Layout(grid_template_columns="repeat(5, 160px)", grid_gap="10px"))

            display(grid)

    # Update whenever a filter changes
    controls = [dataset, age, sex, skin_tone, confirm_type, diagnosis, n_images]

    for control in controls:
        control.observe(update_images, names="value")

    # Initial display
    display(
        widgets.VBox(
            [
                widgets.HTML("<h3>Skin Lesion Image Explorer</h3>"),
                widgets.HBox([dataset, age]),
                widgets.HBox([sex, skin_tone]),
                widgets.HBox([confirm_type, diagnosis]),
                n_images,
                output,
            ]
        )
    )

    update_images()
