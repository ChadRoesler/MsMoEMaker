# SPDX-License-Identifier: AGPL-3.0-or-later
#
# The v2 modifier layer, jammed in from upstream p-e-w/heretic 2.x. Two
# modifiers ship: Abliteration (the classic direction-projection method this
# pipeline has always used) and ARA (Arbitrary-Rank Ablation, upstream 2.x's
# default). The recipe opts in with `abliterate.modifier: ara`; the default
# stays Abliteration because every measured number in this repo is
# ablation-shaped.
#
# These files are upstream code with imports repointed at the vendored
# package paths - replace-not-edit where practical, small adaptations noted
# in-file.
