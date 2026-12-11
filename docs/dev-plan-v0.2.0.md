# Lemonauts v0.2.0.0 — "Defense & Growth" development plan (MBSE)

Session review of v0.1.0.0 against the studio bar (pre-rendered isometric density, painterly
finalized sprites, ornate UI, cinematic VFX, synthesized audio — per portfolio references):

**Kept (already at bar):** in-house `mbse3d` deferred-shading sprite pipeline (SSAO / SSS / rim /
hue-shifted shadow ramps), rigged lemon colonists with IK legs and painted faces, gumdrop flora,
fruit-basket wagon, gilded UI kit, DSP-synthesized SFX + day/night scores, RimWorld-style
designation / zone / job / need / mood core.

**Below bar — fixed this version:**
1. Cycad palms read as sparse dark spikes (narrow leaflets, thin crown) → remade: ringed trunk,
   13 dense pinnate fronds with broad leaflets, upright crown spears, candy-coconut cluster.
2. Campfire: flame sprites were a white blob (ramp mapped all dense pixels to white) and the
   additive light wash was oversized → layered teardrop flame (white-hot low core, gold body,
   red tongues, ember tip), toasted-marshmallow fire ring, restrained light radius.
3. Dev tools wrote previews to foreign hard-coded paths (`/tmp/lemonauts`, `/app/scratch`) →
   all previews now land in `./visual-preview` (repo-relative); scratch goes to system temp.
4. HUD: event log overlapped the Architect tray → log moved to bottom-left; colonist bar and
   work panel now scale to the 30-lemon cap (compact portraits / paging).

**New pillars (RimWorld depth, casual tone):**
- **Ouran raids & combat.** Wealth-scaled raid director; orange raiders (new procedural model:
  war-paint, leaf mohawk, pauldron, citrus-slice shield, candy-glass spear) march from the map
  edge, fight lemons and smash buildings; lemons auto-defend with spears (new work_spear loop);
  health, downed/recovery, routs, loot drops; alert banner, clash VFX, synthesized horn/clash SFX.
- **Persistence.** F5/F9 quick save/load + menu Continue (JSON snapshots in `./saves`).
- **Colony growth.** Migrant lemons join a happy, well-fed colony (up to 30), walking in from
  the shore with a chime and log entry.

**Verification:** headless integration tests (`tools/test_game.py`, `tools/test_v02.py`) drive the
real UI handlers and multi-day accelerated sims incl. raids, saves and migrants; fresh screenshots
in `docs/screenshots`; updated dev renders in `visual-preview`.
