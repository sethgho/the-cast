# Hosting

cast.sethgholson.com is the homied fleet `cast` on CT 113 `celld-1` (see the private
repo `heidihowilson/homied`). Coolify no longer hosts it.

This repository is public, so it has no deploy pipeline: a public repository must not
get a runner next to the deploy key. Deploy by hand from a trusted machine:

    git push deploy@192.168.0.19:/srv/git/the-cast.git master

The host's hook runs `scripts/build-celld.sh` and releases `.celld/`. It prints
`healthy (HTTP 200)` on success.
