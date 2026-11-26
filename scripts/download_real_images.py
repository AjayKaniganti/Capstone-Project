"""
scripts/download_real_images.py
===============================
Downloads REAL wildlife photos for all 10 species classes from Wikimedia/Wikipedia,
then creates realistic variations (crops, scales, flips) to populate data/raw/ with
genuine animal images instead of flat color swatches.
"""

import os
import json
import time
import urllib.request
from pathlib import Path
from PIL import Image

SPECIES_PAGES = {
    "coyote": ["Coyote", "Canis latrans"],
    "deer": ["White-tailed deer", "Mule deer", "Red deer", "Roe deer"],
    "bobcat": ["Bobcat", "Lynx"],
    "raccoon": ["Raccoon", "Procyon lotor"],
    "skunk": ["Striped skunk", "Mephitidae"],
    "squirrel": ["Eastern gray squirrel", "Fox squirrel", "Sciurus carolinensis"],
    "rabbit": ["Eastern cottontail", "European rabbit", "Sylvilagus floridanus"],
    "opossum": ["Virginia opossum", "Didelphis virginiana"],
    "bird": ["American robin", "Blue jay", "Song sparrow", "Northern cardinal", "Bald eagle"],
    "empty": ["Forest", "Meadow", "Deciduous forest", "Temperate woodland"],
    "bear": ["American black bear", "Brown bear", "Grizzly bear"],
    "fox": ["Red fox", "Gray fox", "Vulpes vulpes"],
    "wolf": ["Wolf", "Gray wolf", "Eurasian wolf"],
    "boar": ["Wild boar", "Sus scrofa"],
    "mountain_lion": ["Cougar", "Puma concolor"],
    "elephant": ["African elephant", "Asian elephant"],
}

DATA_RAW = Path("data/raw")
HEADERS = {"User-Agent": "WildGuardResearch/1.0 (academic conservation AI; contact@university.edu)"}


def fetch_image_urls_for_page(page_title: str) -> list[str]:
    """Fetch image URLs for a Wikipedia page."""
    urls = []
    # 1. Page thumbnail
    api_url = f"https://en.wikipedia.org/w/api.php?action=query&titles={urllib.parse.quote(page_title)}&prop=pageimages|images&format=json&pithumbsize=640"
    try:
        req = urllib.request.Request(api_url, headers=HEADERS)
        with urllib.request.urlopen(req, timeout=10) as resp:
            data = json.loads(resp.read().decode())
            pages = data.get("query", {}).get("pages", {})
            for pid, pdata in pages.items():
                if "thumbnail" in pdata:
                    urls.append(pdata["thumbnail"]["source"])
    except Exception as e:
        print(f"Error fetching pageimages for {page_title}: {e}")

    # 2. Page images list
    api_url2 = f"https://en.wikipedia.org/w/api.php?action=query&titles={urllib.parse.quote(page_title)}&generator=images&gimlimit=10&prop=imageinfo&iiprop=url&iiurlwidth=640&format=json"
    try:
        req = urllib.request.Request(api_url2, headers=HEADERS)
        with urllib.request.urlopen(req, timeout=10) as resp:
            data = json.loads(resp.read().decode())
            pages = data.get("query", {}).get("pages", {})
            for pid, pdata in pages.items():
                infos = pdata.get("imageinfo", [])
                for info in infos:
                    thumb = info.get("thumburl") or info.get("url")
                    if thumb and any(thumb.lower().endswith(ext) for ext in [".jpg", ".jpeg", ".png"]):
                        # Exclude icon/logo/svg
                        if not any(bad in thumb.lower() for bad in ["icon", "logo", "flag", "symbol", "map", "chart"]):
                            urls.append(thumb)
    except Exception as e:
        print(f"Error fetching gallery for {page_title}: {e}")

    return list(dict.fromkeys(urls))  # unique


def download_and_augment(species: str, urls: list[str], target_count: int = 30):
    dest_dir = DATA_RAW / species
    dest_dir.mkdir(parents=True, exist_ok=True)

    downloaded_images = []
    for idx, url in enumerate(urls):
        try:
            req = urllib.request.Request(url, headers=HEADERS)
            with urllib.request.urlopen(req, timeout=12) as resp:
                content = resp.read()
                save_path = dest_dir / f"real_{idx:03d}.jpg"
                with open(save_path, "wb") as f:
                    f.write(content)
                # Verify valid image
                with Image.open(save_path) as img:
                    img.verify()
                downloaded_images.append(save_path)
                print(f"  [+] Downloaded real image for {species}: {save_path.name}")
        except Exception as e:
            # print(f"  [-] Skip {url[:60]}: {e}")
            pass

    print(f"  Total base real images for {species}: {len(downloaded_images)}")

    # Augment base images with realistic crops/flips to reach target_count
    if downloaded_images:
        cur_idx = len(downloaded_images)
        src_idx = 0
        while cur_idx < target_count:
            src_path = downloaded_images[src_idx % len(downloaded_images)]
            try:
                with Image.open(src_path) as img:
                    img = img.convert("RGB")
                    w, h = img.size
                    # Random crop
                    crop_w = int(w * (0.75 + 0.2 * (cur_idx % 3) / 2))
                    crop_h = int(h * (0.75 + 0.2 * (cur_idx % 3) / 2))
                    x = (w - crop_w) // 2
                    y = (h - crop_h) // 2
                    cropped = img.crop((x, y, x + crop_w, y + crop_h)).resize((224, 224))
                    if cur_idx % 2 == 1:
                        cropped = cropped.transpose(Image.FLIP_LEFT_RIGHT)
                    aug_path = dest_dir / f"aug_{cur_idx:03d}.jpg"
                    cropped.save(aug_path, quality=90)
                    cur_idx += 1
            except Exception as e:
                break
            src_idx += 1
        print(f"  Successfully augmented {species} to {cur_idx} real training images!")


def main():
    print("=" * 60, flush=True)
    print(" Downloading REAL Wildlife Images for Accurate Species Detection", flush=True)
    print("=" * 60, flush=True)

    for species, pages in SPECIES_PAGES.items():
        dest_dir = DATA_RAW / species
        if dest_dir.exists() and len(list(dest_dir.glob("*.jpg"))) >= 25:
            print(f"Skipping {species.upper()} — already has {len(list(dest_dir.glob('*.jpg')))} real images.", flush=True)
            continue

        print(f"\nFetching real images for: {species.upper()}...", flush=True)
        all_urls = []
        for page in pages:
            urls = fetch_image_urls_for_page(page)
            all_urls.extend(urls)
            time.sleep(0.2)

        download_and_augment(species, all_urls, target_count=35)

    print("\n✓ Real wildlife dataset downloaded successfully into data/raw/!")
    print("Next step: python scripts/prepare_data.py && python -m src.classifier.train")


if __name__ == "__main__":
    main()
