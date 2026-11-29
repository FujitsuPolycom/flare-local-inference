-------------------- MODULE CheckpointReservation --------------------
EXTENDS Naturals, FiniteSets, Sequences

CONSTANT RequestCount, RowCount, MaxFence
VARIABLE state

Requests == 1..RequestCount
Rows == 1..RowCount
Free == 0
Guard == 1
Armed == 2
Copying == 3
Published == 4
Retired == 5
Mandatory == 6
Empty == [phase |-> Free, owner |-> 0, fence |-> 0]
Initial == [rows |-> [row \in Rows |-> Empty],
            live |-> Requests, deferred |-> {},
            submitted |-> 0, completed |-> 0,
            uses |-> [row \in Rows |-> 0]]
Init == state = Initial

Owned(st, request) == {row \in Rows : st.rows[row].owner = request
                                  /\ st.rows[row].phase \in {Guard, Armed, Copying}}
Captures(st, request) == {row \in Owned(st, request) : st.rows[row].phase \in {Armed, Copying}}
Guards(st, request) == {row \in Owned(st, request) : st.rows[row].phase = Guard}

ReserveGuard(before, after, request, row) ==
    /\ request \in before.live
    /\ Guards(before, request) = {}
    /\ before.rows[row].phase = Free
    /\ after = [before EXCEPT !.rows[row] = [phase |-> Guard, owner |-> request, fence |-> 0]]

ArmGuard(before, after, row) ==
    /\ before.rows[row].phase = Guard
    /\ before.rows[row].owner \notin before.deferred
    /\ Captures(before, before.rows[row].owner) = {}
    /\ after = [before EXCEPT !.rows[row].phase = Armed]

ReserveExtra(before, after, request, row) ==
    /\ request \in before.live
    /\ request \notin before.deferred
    /\ Captures(before, request) = {}
    /\ before.rows[row].phase = Free
    /\ after = [before EXCEPT !.rows[row] = [phase |-> Armed, owner |-> request, fence |-> 0]]

\* Terminal allocation after GPU work drains, including early finish and marginal-value
\* eviction gating. Deferred requests must refuse terminal capture (row = 0). The eviction
\* branch reclaims one eligible published row whose GPU use has completed.
TerminalDestination(before, after, request, row, canEvict) ==
    /\ request \in before.live
    /\ Captures(before, request) = {}
    /\ IF row = 0 THEN after = before
       ELSE /\ request \notin before.deferred
            /\ (\/ ReserveExtra(before, after, request, row)
                \/ /\ canEvict
                   /\ before.rows[row].phase = Published
                   /\ before.uses[row] <= before.completed
                   /\ after = [before EXCEPT !.rows[row] = [phase |-> Armed, owner |-> request, fence |-> 0]])

Produce(before, after, row) ==
    /\ before.rows[row].phase = Armed
    /\ before.rows[row].fence = 0
    /\ before.submitted < MaxFence
    /\ after = [before EXCEPT !.submitted = @ + 1,
                              !.rows[row].fence = before.submitted + 1,
                              !.uses[row] = before.submitted + 1]

StartCopy(before, after, row) ==
    /\ before.rows[row].phase = Armed
    /\ before.rows[row].owner \notin before.deferred
    /\ before.rows[row].fence > 0
    /\ before.rows[row].fence <= before.completed
    /\ before.submitted < MaxFence
    /\ after = [before EXCEPT !.submitted = @ + 1,
                              !.rows[row].phase = Copying,
                              !.rows[row].fence = before.submitted + 1,
                              !.uses[row] = before.submitted + 1]

Complete(before, after) ==
    /\ before.completed < before.submitted
    /\ \A row \in Rows :
        (before.rows[row].owner \in before.deferred /\ before.rows[row].phase = Armed)
            => before.rows[row].fence > before.completed + 1
    /\ after = [before EXCEPT !.completed = @ + 1]

DeferPrefill(before, after, request) ==
    /\ request \in before.live
    /\ Captures(before, request) = {}
    /\ before.submitted < MaxFence
    /\ after = [before EXCEPT !.submitted = @ + 1,
                              !.deferred = @ \cup {request}]

OptionalGuard(before, after, request) ==
    before = after \/ (\E row \in Rows : ReserveGuard(before, after, request, row))

ArmAndProduceTerminal(before, after, request, row) ==
    /\ request \in before.live
    /\ request \in before.deferred
    /\ Captures(before, request) = {}
    /\ before.submitted < MaxFence
    /\ \E guarded \in {before} \cup
        {[before EXCEPT !.rows[guard] = [phase |-> Guard, owner |-> request, fence |-> 0]] : guard \in Rows} :
        /\ OptionalGuard(before, guarded, request)
        /\ (guarded.rows[row].phase = Free
            \/ (guarded.rows[row].phase = Guard /\ guarded.rows[row].owner = request))
        /\ after = [guarded EXCEPT !.submitted = @ + 1,
                                   !.rows[row] = [phase |-> Armed, owner |-> request, fence |-> before.submitted + 1],
                                   !.uses[row] = before.submitted + 1]

CompleteTerminal(before, after, request) ==
    /\ before.completed < before.submitted
    /\ request \in before.deferred
    /\ \A row \in Rows :
        (before.rows[row].owner \in before.deferred \ {request} /\ before.rows[row].phase = Armed)
            => before.rows[row].fence > before.completed + 1
    /\ after = [before EXCEPT !.completed = @ + 1,
                              !.deferred = @ \ {request}]

Publish(before, after, row) ==
    /\ before.rows[row].phase = Copying
    /\ before.rows[row].fence <= before.completed
    /\ after = [before EXCEPT !.rows[row].phase = Published]

Cancel(before, after, request) ==
    /\ request \in before.live
    /\ after = [before EXCEPT !.live = @ \ {request},
        !.deferred = @ \ {request},
        !.rows = [row \in Rows |->
            IF row \in Owned(before, request)
            THEN IF before.rows[row].phase = Guard THEN Empty
                 ELSE [before.rows[row] EXCEPT !.phase = Retired]
            ELSE before.rows[row]]]

ReleaseGuard(before, after, row) ==
    /\ before.rows[row].phase = Guard
    /\ after = [before EXCEPT !.rows[row] = Empty]

MandatoryAllocation(before, after, row) ==
    /\ before.rows[row].phase \in {Free, Guard}
    /\ after = [before EXCEPT !.rows[row] = [phase |-> Mandatory, owner |-> 0, fence |-> 0]]

ReleaseMandatory(before, after, row) ==
    /\ before.rows[row].phase = Mandatory
    /\ after = [before EXCEPT !.rows[row] = Empty]

Evict(before, after, row) ==
    /\ before.rows[row].phase = Published
    /\ after = [before EXCEPT !.rows[row].phase = Retired]

Reclaim(before, after, row) ==
    /\ before.rows[row].phase = Retired
    /\ before.rows[row].fence <= before.completed
    /\ after = [before EXCEPT !.rows[row] = Empty]

ArmAndProduce(before, after, request, row) ==
    \E guarded \in {before} \cup
        {[before EXCEPT !.rows[guard] = [phase |-> Guard, owner |-> request, fence |-> 0]] : guard \in Rows} :
        /\ OptionalGuard(before, guarded, request)
        /\ LET armed == [guarded EXCEPT !.rows[row] = [phase |-> Armed, owner |-> request, fence |-> 0]]
           IN /\ (ReserveExtra(guarded, armed, request, row) \/ ArmGuard(guarded, armed, row))
              /\ Produce(armed, after, row)

CompleteAndPublish(before, after, row) ==
    LET completed == [before EXCEPT !.completed = @ + 1]
    IN Complete(before, completed) /\ Publish(completed, after, row)

CancelAndReclaim(before, after, request) ==
    LET cancelled == [before EXCEPT !.live = @ \ {request},
        !.deferred = @ \ {request},
        !.rows = [row \in Rows |->
            IF row \in Owned(before, request)
            THEN IF before.rows[row].phase = Guard THEN Empty
                 ELSE [before.rows[row] EXCEPT !.phase = Retired]
            ELSE before.rows[row]]]
    IN /\ Cancel(before, cancelled, request)
       /\ after = [cancelled EXCEPT !.rows = [row \in Rows |->
            IF cancelled.rows[row].phase = Retired /\ cancelled.rows[row].fence <= cancelled.completed
            THEN Empty ELSE cancelled.rows[row]]]

CompleteAndReclaim(before, after) ==
    LET completed == [before EXCEPT !.completed = @ + 1]
    IN /\ Complete(before, completed)
       /\ after = [completed EXCEPT !.rows = [row \in Rows |->
            IF completed.rows[row].phase = Retired /\ completed.rows[row].fence <= completed.completed
            THEN Empty ELSE completed.rows[row]]]

Next == (\E request \in Requests, row \in Rows : ReserveGuard(state, state', request, row))
     \/ (\E row \in Rows : ArmGuard(state, state', row))
     \/ (\E request \in Requests, row \in Rows : ReserveExtra(state, state', request, row))
     \/ (\E row \in Rows : Produce(state, state', row))
     \/ (\E row \in Rows : StartCopy(state, state', row))
     \/ Complete(state, state')
     \/ (\E request \in Requests : DeferPrefill(state, state', request))
     \/ (\E request \in Requests, row \in Rows : ArmAndProduceTerminal(state, state', request, row))
     \/ (\E request \in Requests : CompleteTerminal(state, state', request))
     \/ (\E row \in Rows : Publish(state, state', row))
     \/ (\E request \in Requests : Cancel(state, state', request))
     \/ (\E row \in Rows : MandatoryAllocation(state, state', row))
     \/ (\E row \in Rows : ReleaseMandatory(state, state', row))
     \/ (\E row \in Rows : Evict(state, state', row))
     \/ (\E row \in Rows : Reclaim(state, state', row))
     \/ (\E request \in Requests, row \in Rows : ArmAndProduce(state, state', request, row))
     \/ (\E row \in Rows : CompleteAndPublish(state, state', row))
     \/ (\E request \in Requests : CancelAndReclaim(state, state', request))
     \/ CompleteAndReclaim(state, state')
     \/ (\E row \in Rows : ReleaseGuard(state, state', row))
     \/ (\E request \in Requests, row \in Rows \cup {0}, canEvict \in BOOLEAN :
              TerminalDestination(state, state', request, row, canEvict))
     \/ UNCHANGED state

WellTyped(st) ==
    /\ st.live \subseteq Requests
    /\ st.deferred \subseteq st.live
    /\ st.completed \in 0..st.submitted
    /\ st.submitted \in 0..MaxFence
    /\ \A row \in Rows :
        /\ st.rows[row].phase \in Free..Mandatory
        /\ st.rows[row].owner \in 0..RequestCount
        /\ st.rows[row].fence \in 0..st.submitted
        /\ st.uses[row] \in 0..st.submitted
OutstandingUseRetainsRowAt(st) == \A row \in Rows :
    st.uses[row] > st.completed => st.rows[row].phase \in {Armed, Copying, Retired}
PublicationWaitsForCopyAt(st) == \A row \in Rows :
    st.rows[row].phase = Published => st.rows[row].fence <= st.completed
OneGuardAndCapturePerRequestAt(st) == \A request \in Requests :
    Cardinality(Guards(st, request)) <= 1 /\ Cardinality(Captures(st, request)) <= 1
CancelledRequestsHaveNoReservationAt(st) == \A request \in Requests \ st.live : Owned(st, request) = {}
GuardsHaveNoGPUUseAt(st) == \A row \in Rows : st.rows[row].phase = Guard => st.rows[row].fence = 0
DeferredHasNoReadyCaptureAt(st) == \A row \in Rows :
    st.rows[row].owner \in st.deferred =>
        /\ st.rows[row].phase # Copying
        /\ (st.rows[row].phase = Armed => st.rows[row].fence > st.completed)

ObservedSafe(st) ==
    /\ WellTyped(st)
    /\ OutstandingUseRetainsRowAt(st)
    /\ PublicationWaitsForCopyAt(st)
    /\ OneGuardAndCapturePerRequestAt(st)
    /\ CancelledRequestsHaveNoReservationAt(st)
    /\ GuardsHaveNoGPUUseAt(st)
    /\ DeferredHasNoReadyCaptureAt(st)

TypeOK == WellTyped(state)
OutstandingUseRetainsRow == OutstandingUseRetainsRowAt(state)
PublicationWaitsForCopy == PublicationWaitsForCopyAt(state)
OneGuardAndCapturePerRequest == OneGuardAndCapturePerRequestAt(state)
CancelledRequestsHaveNoReservation == CancelledRequestsHaveNoReservationAt(state)
GuardsHaveNoGPUUse == GuardsHaveNoGPUUseAt(state)
DeferredHasNoReadyCapture == DeferredHasNoReadyCaptureAt(state)

RECURSIVE LiveMaskUpTo(_, _)
LiveMaskUpTo(live, r) ==
    IF r = 0 THEN 0
    ELSE (IF r \in live THEN 2 ^ (r - 1) ELSE 0) + LiveMaskUpTo(live, r - 1)

RowProjection(st, row) == <<st.rows[row].phase, st.rows[row].owner, st.rows[row].fence, st.uses[row]>>
RECURSIVE RowsProjection(_, _)
RowsProjection(st, row) ==
    IF row > RowCount THEN <<>>
    ELSE RowProjection(st, row) \o RowsProjection(st, row + 1)

Projection(st) ==
    <<st.submitted, st.completed, LiveMaskUpTo(st.live, RequestCount),
      LiveMaskUpTo(st.deferred, RequestCount)>> \o RowsProjection(st, 1)

FromProjection(p) ==
    [submitted |-> p[1], completed |-> p[2],
     live |-> {request \in Requests : (p[3] \div (2 ^ (request - 1))) % 2 = 1},
     deferred |-> {request \in Requests : (p[4] \div (2 ^ (request - 1))) % 2 = 1},
     rows |-> [row \in Rows |-> [phase |-> p[5 + (row - 1) * 4],
                                   owner |-> p[6 + (row - 1) * 4],
                                   fence |-> p[7 + (row - 1) * 4]]],
     uses |-> [row \in Rows |-> p[8 + (row - 1) * 4]]]

ObservedState(p) == FromProjection(p)

AllowedEdge(edge) ==
    LET before == FromProjection(edge[1])
        action == edge[2]
        after == FromProjection(edge[3])
    IN /\ Projection(before) = edge[1]
       /\ Projection(after) = edge[3]
       /\ ObservedSafe(before)
       /\ ObservedSafe(after)
       /\ CASE action[1] = 1 -> ReserveGuard(before, after, action[2], action[3])
            [] action[1] = 2 -> ArmGuard(before, after, action[3])
            [] action[1] = 3 -> Produce(before, after, action[3])
            [] action[1] = 4 -> StartCopy(before, after, action[3])
            [] action[1] = 5 -> Complete(before, after)
            [] action[1] = 6 -> Publish(before, after, action[3])
            [] action[1] = 7 -> Cancel(before, after, action[2])
            [] action[1] = 8 -> MandatoryAllocation(before, after, action[3])
            [] action[1] = 9 -> ReleaseMandatory(before, after, action[3])
            [] action[1] = 10 -> Evict(before, after, action[3])
            [] action[1] = 11 -> Reclaim(before, after, action[3])
            [] action[1] = 12 -> ReserveExtra(before, after, action[2], action[3])
            [] action[1] = 13 -> ArmAndProduce(before, after, action[2], action[3])
            [] action[1] = 14 -> CompleteAndPublish(before, after, action[3])
            [] action[1] = 15 -> CancelAndReclaim(before, after, action[2])
            [] action[1] = 16 -> CompleteAndReclaim(before, after)
            [] action[1] = 17 -> ReleaseGuard(before, after, action[3])
            [] action[1] = 18 -> TerminalDestination(before, after, action[2], action[3], FALSE)
            [] action[1] = 19 -> TerminalDestination(before, after, action[2], action[3], TRUE)
            [] action[1] = 20 -> DeferPrefill(before, after, action[2])
            [] action[1] = 21 -> ArmAndProduceTerminal(before, after, action[2], action[3])
            [] action[1] = 22 -> CompleteTerminal(before, after, action[2])
            [] OTHER -> FALSE

Spec == Init /\ [][Next]_state
=============================================================================
