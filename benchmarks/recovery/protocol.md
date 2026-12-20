# WASB recovery evaluation

Use stride-one WASB Tennis at its pinned threshold and native image coordinates.
Freeze its output before recovery. Compare on identical frame IDs. Count visible
centers within 12 px as correct, larger errors as wrong, and any prediction on
an absent frame as a false alarm. Match both error counts within each cohort.
A wrong location also fails to recover the visible ball. Ignore unreviewed frames.
For TrackNet CSVs use visibility 1 and 0 only. Exclude ambiguous codes 2 and 3.
Treat the existing amateur reviews as targeted cases, not an estimate of prevalence.

The original floor is 0.10. On the 12 broadcast and three amateur clips the
first setting on the 0.05 grid that preserved both error counts across both
cohorts was 0.45. Freeze 0.45 before scoring additional footage. Also report
0.10 and the grid for diagnosis. A retrospective matched operating point
does not guarantee a fixed error rate on new footage. Report the additional
sample separately, retaining its original visibility and exclusion decisions.
