"""Check the public Scholar profile and publish citation-only edits to GitHub.

Run with Python 3 and authenticated gh. Does not pull, push, or modify a checkout.
"""
import base64
import json
import subprocess
from datetime import date
from shutil import which

from update_citations import refresh

PROFILE = 'https://scholar.google.com/citations?user=p4zxPP8AAAAJ&hl=en&pagesize=100'
PAGE = 'repos/lawrence-cj/lawrence-cj.github.io/contents/index.html'


def main():
    gh = which('gh')
    if not gh:
        raise SystemExit('GitHub CLI unavailable')
    profile = subprocess.check_output([
        'curl', '--fail', '--silent', '--show-error', '--location',
        '--max-time', '40', '--retry', '2', PROFILE
    ], timeout=150)
    # Use the published branch as the base. Never execute code from the remote.
    api = [gh, 'api', '--hostname', 'github.com']
    remote = json.loads(subprocess.check_output(api + [PAGE + '?ref=master'], timeout=45))
    original = base64.b64decode(remote['content']).decode('utf-8')
    updated = refresh(original, profile, date.today(), only_changed=True)
    print(date.today(), 'Verified records:', original.count('data-scholar='), flush=True)
    if updated == original:
        print('Counts unchanged')
        return
    # GitHub rejects this update if someone else has edited index.html meanwhile.
    payload = dict(branch='master', sha=remote['sha'], message='Refresh Google Scholar citations',
                   content=base64.b64encode(updated.encode('utf-8')).decode('ascii'))
    result = subprocess.check_output(api + ['--method', 'PUT', PAGE, '--input', '-'],
                                     input=json.dumps(payload).encode('utf-8'), timeout=60)
    print('Published', json.loads(result)['commit']['sha'])


if __name__ == '__main__':
    main()
