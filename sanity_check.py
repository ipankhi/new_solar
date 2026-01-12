from pathlib import Path
import re

def rename_and_check(source_dir, target_dir):

    source_dir = Path(source_dir)
    target_dir = Path(target_dir)

    for file in source_dir.iterdir():
        if file.is_file():
            # Step 1: Replace spaces with underscore and rename physically
            clean_name = file.name.replace(" ", "_")
            if clean_name != file.name:
                clean_path = file.with_name(clean_name)
                file.rename(clean_path)
                file = clean_path  # update reference
                print(f"Renamed (spaces): {clean_name}")

            # Step 2: Remove _DDMMYYYY for comparison only
            base_name = re.sub(r'_\d{8}$', '', file.stem)
            check_name = base_name + file.suffix

            # Step 3: Check in target folder
            target_file = target_dir / check_name
            if target_file.exists():
                print(f"✔ Exists in target: {check_name}")
            else:
                print(f"✘ Missing in target: {check_name}")
