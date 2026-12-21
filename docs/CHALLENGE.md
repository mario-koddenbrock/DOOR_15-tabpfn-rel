# Advent of TabPFN, Door 15: TabPFN-Rel Challenge

Open. Entries close 5 Jan 2027, 23:59 CET. Prize: €500 gift card.
Up to 3 entries per person; editable until the door closes.
If you run out of API limits, request an increase and mention ADVENT26.

## Story

The workshop's records are a tangle: one table of children, one of wish lists, one of toys, one
of deliveries, all linked by IDs. Elf Bramble has spent every December joining them into one giant
spreadsheet before anyone could predict anything. This year he has TabPFN-Rel, which works on all
the tables at once. He is cautiously excited and wants to see what it can really do.

## The challenge

TabPFN-Rel is a harness for TabPFN that makes predictions on relational databases without
flattening them by hand.

Pick one of three tracks:

- **Apply it:** find a use case where relational prediction makes sense and show TabPFN-Rel solving
  it. Extra points for strong baselines it still beats, novel high-impact applications, and
  reporting when and why it did or did not work.
- **Integrate it:** plug TabPFN-Rel into something people already use: a data stack, a BI tool, an
  agent, a web app. Extra points for a fast, easy setup and for showing how the integration adds
  value or saves time.
- **Improve it:** find a weakness of TabPFN-Rel and do something about it. Are there relational
  prediction tasks it cannot cover yet? Can TabPFN(-Rel) handle data types like dicts, sequences
  and lists? Anything in the spirit of making structured data understandable to TabPFN goes.

Novelty and creativity are what the judges care about most. A small idea done well beats a big
idea half finished.

## What to submit (the simplest version that counts)

- A dataset with at least two linked tables (RelBench and the CTU relational repository are a
  starting point; your own data is even better).
- One prediction task on it, for example "will this customer place another order in the next 30 days".
- Run TabPFN-Rel on it and report the result.
- A README explaining the data, the task and what you found, plus a short video.

## Standout submissions

- A real baseline: hand-engineered features plus a GBDT, or a graph neural net, so the gain is measurable.
- A problem that would be painful to flatten by hand, where the relational approach clearly helps.
- Clear reporting, including where TabPFN-Rel did not help.

## What the judges will look for

- Novelty and creativity above all.
- A creative use case that is genuinely relational, where Bramble would see why the old spreadsheet
  approach falls short.
- An explainer video (ideally): the tables, the task, and the result.
- Quality of the comparison.
- Clarity.

## Submission form

- GitHub repo, public, with a README that explains how to run it.
- Which track, which tables, and what did TabPFN-Rel do with them?
- YouTube link, about 3 minutes.

## Resources

- TabPFN-Rel repo and docs
- RelArena-α benchmark, example notebook, launch blog
- RelArena-α / TabPFN-Rel paper
- RelBench datasets, CTU relational repository
- TabPFN repo and docs
