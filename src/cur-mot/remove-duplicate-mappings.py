#!/usr/bin/env python3
"""
Remove duplicated signature mappings within signature blocks
"""
from lxml import etree
from pyriksdagen.args import (
    fetch_parser,
    impute_args,
)
from pyriksdagen.io import (
    parse_tei,
    write_tei,
)
from pyriksdagen.metadata import (
    load_Corpus_metadata,
)
from pyriksdagen.segmentation import (
    detect_mp,
    intro_to_dict
)
from pyriksdagen.db import filter_db, load_expressions

from pyriksdagen.utils import (
    get_data_location,
    infer_metadata,
    first_and_last_names,
    TEI_NS,
    XML_NS
)
from tqdm import tqdm
import polars as pl
import re
from trainerlog import get_logger
import datetime

LOGGER = get_logger("map-signatures")
IORT_REGEX = re.compile('^i [A-ZÀ-Þ\\-][a-zß-ÿ\\-]{1,15}')
NAME_REGEX = re.compile('^[A-ZÀ-Þ\\-][a-zß-ÿ\\-]{1,15} [A-ZÀ-Þ\\-][a-zß-ÿ\\-]{1,15}$')

def remove_dups(signatureBlock, iorts, expressions=None, strict_merge=True):
    removed = 0
    id_counts = dict()
    for item in signatureBlock.findall(f".//{TEI_NS}item"):
        person_id = item.get("who", "unknown")
        if person_id != "unknown":
            id_counts[person_id] = id_counts.get(person_id, 0) + 1

    for item in signatureBlock.findall(f".//{TEI_NS}item"):
        person_id = item.get("who", "unknown")
        if id_counts.get(person_id, 0) >= 2:
            t = " ".join(item.text.split()).replace(".", "").replace(".", "")
            just_iort = t.split()[0] in iorts
            if just_iort or IORT_REGEX.search(t) is not None:
                removed += 1
                LOGGER.info(f"Remove {t} (just iort: {just_iort})")
                del item.attrib["who"]
                if item.attrib.get("type") == "signature":
                    del item.attrib["type"]
                id_counts[person_id] = id_counts.get(person_id, 0) - 1

    items = list(signatureBlock.findall(f".//{TEI_NS}item"))
    for item0, item1 in zip(items[:-1], items[1:]):
        person0 = item0.get("who", "unknown")
        person1 = item1.get("who", "unknown")

        if item0.text is not None:
            t0 = " ".join(item0.text.split())
            t1 = " ".join(item1.text.split())
            ad_hoc = "son" not in t0.lower() and "én" not in t0.lower()
            if strict_merge:
                ad_hoc = ad_hoc and len(t0) <= 7
                ad_hoc = ad_hoc and "name" not in intro_to_dict(t0)
            if person1 != "unknown" and person0 == person1 and ad_hoc:
                LOGGER.info(f"Merge : '{t0}' and '{t1}'")
                item0.text = t0 + " " + t1
                item1.text = None
                removed += 1
                id_counts[person0] = id_counts.get(person0, 0) - 1

            elif person1 != "unknown" and person0 == person1 and t0 == t1:
                LOGGER.info(f"Merge : '{t0}' and '{t1}'")
                item1.text = None
                id_counts[person0] = id_counts.get(person0, 0) - 1
                removed += 1


    for item in signatureBlock.findall(f".//{TEI_NS}item"):
        parent = item.getparent()
        if item.text is None and removed >= 1:
            parent.remove(item)

    items = list(signatureBlock.findall(f".//{TEI_NS}item"))
    for item in items:
        person_id = item.get("who", "unknown")
        if id_counts.get(person_id, 0) >= 2:
            t = " ".join(item.text.split()).replace(".", "").replace(".", "")
            ad_hoc = t[0] == "i" or (not t[0].isalpha()) or t[0] == t[0].lower()
            d = intro_to_dict(t)
            if ad_hoc:
                removed += 1
                LOGGER.info(f"Remove {t} ({d})")
                item.attrib["who"] = "unknown"
                if item.attrib.get("type") == "signature":
                    del item.attrib["type"]
                id_counts[person_id] = id_counts.get(person_id, 0) - 1


    for item in list(signatureBlock.findall(f".//{TEI_NS}item")):
        person_id = item.get("who", "unknown")
        if id_counts.get(person_id, 0) >= 2:
            t = " ".join(item.text.split())
            if NAME_REGEX.search(t) is None:
                removed += 1
                LOGGER.info(f"Remove {t} ({d})")
                item.attrib["who"] = "unknown"
                id_counts[person_id] = id_counts.get(person_id, 0) - 1

    for item in list(signatureBlock.findall(f".//{TEI_NS}item"))[::-1]:
        person_id = item.get("who", "unknown")
        if id_counts.get(person_id, 0) >= 2:
            removed += 1
            LOGGER.info(f"Remove {t} ({d})")
            item.attrib["who"] = "unknown"
            id_counts[person_id] = id_counts.get(person_id, 0) - 1

    return removed

def main(args):
    metadata_location = get_data_location("metadata")

    df_names = pl.read_csv(f'{metadata_location}/name.csv')
    df_iort = pl.read_csv(f'{metadata_location}/location_specifier.csv')
    first_names, last_names, iort = first_and_last_names(df_names, df_iort)

    removed = 0
    for i, motion in enumerate(tqdm(sorted(args.motions))):
        py = motion.split("/")[2]
        if py in ["fort", "reg"]:
            continue
        root, ns = parse_tei(motion)

        # Filter db to only include MPs that had a mandate that year
        metadata = infer_metadata(motion)

        blocks = root.findall(f".//{ns['tei_ns']}signatureBlock")
        for signatureBlock in blocks:
            freshly_removed = remove_dups(signatureBlock, iort, strict_merge=not args.aggressive_merge)
            if freshly_removed >= 1:
                LOGGER.info(f"freshly removed {freshly_removed} in {motion}")
            removed += freshly_removed

        write_tei(root, motion)

    LOGGER.train(f"Total removed duplicates {removed}")



if __name__ == '__main__':
    parser = fetch_parser("motions", docstring=__doc__)
    parser.add_argument("--aggressive-merge", type=bool, default=False, help="Merge two signatures even without extra checks passing")
    parser.add_argument("--metadata-location",
                        type=str,
                        default="input/metadata/db.parquet",
                        help="path to compiled metadata db")
    args = parser.parse_args()
    LOGGER.info(f"args: {args}")
    main(impute_args(args))
