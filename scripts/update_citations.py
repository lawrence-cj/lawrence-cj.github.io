"""Refresh the homepage from a saved public Scholar profile HTML file.

Run python3 scripts/update_citations.py profile.html after saving the linked
profile with all rows visible. Match by Scholar ID, never by rank or title.
"""
import argparse
from datetime import date
from pathlib import Path
import re

INDEX = Path(__file__).resolve().parents[1] / 'index.html'


def refresh(page, profile, as_of, only_changed=False):
    original = page
    counts = {}
    for row in re.findall(rb'<tr class="gsc_a_tr".*?</tr>', profile, re.S):
        key = re.search(rb'citation_for_view=p4zxPP8AAAAJ:([\w-]+)', row)
        count = re.search(rb'class="gsc_a_ac gs_ibl">([0-9,]*)</a>', row)
        if key and count:
            identifier = key[1].decode()
            if identifier in counts:
                raise ValueError(f'Duplicate Scholar record for {identifier}')
            counts[identifier] = count[1].decode().replace(',', '')
    if not any(counts.values()):
        raise ValueError('No citation counts found for this profile')

    def update(match):
        key, old = match.groups()
        if key not in counts or (old and not counts[key]):
            raise ValueError(f'Missing Scholar record or count for {key}')
        return f'data-scholar="{key}" data-citations="{counts[key]}"'

    page, total = re.subn(r'data-scholar="([\w-]+)" data-citations="(\d*)"', update, page)
    if not total or total != page.count('<article class="paper"'):
        raise ValueError('Check that every paper has a Scholar ID and citation attribute')
    if only_changed and page == original:
        return original
    stamp = f'<time id="citation-date" datetime="{as_of.isoformat()}">{as_of:%b} {as_of.day}, {as_of.year}</time>'
    page, dates = re.subn(r'<time id="citation-date"[^>]*>.*?</time>', stamp, page)
    if dates != 1:
        raise ValueError('Missing or duplicate citation date')
    return page


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('profile', type=Path)
    parser.add_argument('--as-of', type=date.fromisoformat, default=date.today())
    parser.add_argument('--only-changed', action='store_true', help='Skip date-only changes')
    args = parser.parse_args()
    original = INDEX.read_text(encoding='utf-8')
    updated = refresh(original, args.profile.read_bytes(), args.as_of, args.only_changed)
    if original != updated:
        INDEX.write_text(updated, encoding='utf-8')
    print(f'Checked {original.count("data-scholar=")} papers. Changed: {updated != original}')
