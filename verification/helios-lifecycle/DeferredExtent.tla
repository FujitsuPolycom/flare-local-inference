------------------------ MODULE DeferredExtent ------------------------
EXTENDS Naturals, Sequences, FiniteSets

CONSTANT MaxPending
VARIABLE state

Ranks == {0, 1}

Unloaded == 0
Reading == 1
Verifying == 2
Verified == 3
FailedClosed == 4
RankPhases == {Unloaded, Reading, Verifying, Verified, FailedClosed}

Idle == 0
WaitingQuiesce == 1
Activating == 2
Active == 3
Aborted == 4
Poisoned == 5
CoordPhases == {Idle, WaitingQuiesce, Activating, Active, Aborted, Poisoned}

Initial ==
    [phase |-> [r \in Ranks |-> Unloaded],
     readyFlag |-> [r \in Ranks |-> 0],
     coord |-> Idle,
     pending |-> 0,
     unmapped |-> FALSE,
     midStepFlip |-> FALSE]

Init == state = Initial

AllVerified(st) == \A r \in Ranks : st.phase[r] = Verified
NoActiveWorkers(st) == \A r \in Ranks : st.phase[r] \notin {Reading, Verifying}

BeginRead(before, after, r) ==
    /\ ~before.unmapped
    /\ before.coord = Idle
    /\ before.phase[r] = Unloaded
    /\ after = [before EXCEPT !.phase[r] = Reading]

BeginVerify(before, after, r) ==
    /\ before.phase[r] = Reading
    /\ after = [before EXCEPT !.phase[r] = Verifying]

MarkVerified(before, after, r) ==
    /\ before.phase[r] = Verifying
    /\ after = [before EXCEPT !.phase[r] = Verified]

MarkFailedClosed(before, after, r) ==
    /\ before.phase[r] \in {Reading, Verifying}
    /\ after = [before EXCEPT
        !.phase[r] = FailedClosed,
        !.coord = IF before.coord \in {Idle, WaitingQuiesce} THEN Aborted ELSE before.coord]

SubmitStep(before, after) ==
    /\ ~before.unmapped
    /\ before.coord \notin {WaitingQuiesce, Activating, Poisoned}
    /\ before.pending < MaxPending
    /\ after = [before EXCEPT !.pending = @ + 1]

CompleteStep(before, after) ==
    /\ before.pending > 0
    /\ after = [before EXCEPT !.pending = @ - 1]

RequestQuiesce(before, after) ==
    /\ ~before.unmapped
    /\ before.coord = Idle
    /\ AllVerified(before)
    /\ after = [before EXCEPT !.coord = WaitingQuiesce]

BeginActivate(before, after) ==
    /\ ~before.unmapped
    /\ before.coord = WaitingQuiesce
    /\ before.pending = 0
    /\ AllVerified(before)
    /\ after = [before EXCEPT !.coord = Activating]

PublishReadyFlag(before, after, r) ==
    /\ ~before.unmapped
    /\ before.coord = Activating
    /\ before.pending = 0
    /\ AllVerified(before)
    /\ before.readyFlag[r] = 0
    /\ after = [before EXCEPT
        !.readyFlag[r] = 1,
        !.midStepFlip = before.midStepFlip \/ before.pending > 0]

FinishActivate(before, after) ==
    /\ ~before.unmapped
    /\ before.coord = Activating
    /\ before.pending = 0
    /\ \A r \in Ranks : before.readyFlag[r] = 1
    /\ after = [before EXCEPT !.coord = Active]

RollbackAbort(before, after) ==
    /\ ~before.unmapped
    /\ before.coord = Activating
    /\ before.pending = 0
    /\ after = [before EXCEPT
        !.readyFlag = [r \in Ranks |-> 0],
        !.coord = Aborted]

PoisonRollback(before, after) ==
    /\ ~before.unmapped
    /\ before.coord = Activating
    /\ before.pending = 0
    /\ \E r \in Ranks : before.readyFlag[r] = 1
    /\ after = [before EXCEPT !.coord = Poisoned]

Unmap(before, after) ==
    /\ ~before.unmapped
    /\ before.pending = 0
    /\ before.coord # Activating
    /\ NoActiveWorkers(before)
    /\ after = [before EXCEPT !.unmapped = TRUE]

Next == (\E r \in Ranks : BeginRead(state, state', r))
     \/ (\E r \in Ranks : BeginVerify(state, state', r))
     \/ (\E r \in Ranks : MarkVerified(state, state', r))
     \/ (\E r \in Ranks : MarkFailedClosed(state, state', r))
     \/ SubmitStep(state, state')
     \/ CompleteStep(state, state')
     \/ RequestQuiesce(state, state')
     \/ BeginActivate(state, state')
     \/ (\E r \in Ranks : PublishReadyFlag(state, state', r))
     \/ FinishActivate(state, state')
     \/ RollbackAbort(state, state')
     \/ PoisonRollback(state, state')
     \/ Unmap(state, state')
     \/ UNCHANGED state

WellTyped(st) ==
    /\ \A r \in Ranks : st.phase[r] \in RankPhases
    /\ \A r \in Ranks : st.readyFlag[r] \in {0, 1}
    /\ st.coord \in CoordPhases
    /\ st.pending \in 0..MaxPending
    /\ st.unmapped \in BOOLEAN
    /\ st.midStepFlip \in BOOLEAN

NoMidStepActivationAt(st) ==
    /\ ~st.midStepFlip
    /\ st.coord = Activating => st.pending = 0

UnanimousVerificationRequiredAt(st) ==
    \A r \in Ranks : st.readyFlag[r] = 1 => (\A p \in Ranks : st.phase[p] = Verified)

NoTornFlagAcrossRanksAt(st) ==
    st.pending > 0 => \A r1, r2 \in Ranks : st.readyFlag[r1] = st.readyFlag[r2]

NoUnmapWhileReadingOrInflightAt(st) ==
    st.unmapped => (st.pending = 0 /\ NoActiveWorkers(st))

NoStepAfterPoisonAt(st) ==
    st.coord = Poisoned => st.pending = 0

ObservedSafe(st) ==
    /\ WellTyped(st)
    /\ NoMidStepActivationAt(st)
    /\ UnanimousVerificationRequiredAt(st)
    /\ NoTornFlagAcrossRanksAt(st)
    /\ NoUnmapWhileReadingOrInflightAt(st)
    /\ NoStepAfterPoisonAt(st)

TypeOK == WellTyped(state)
NoMidStepActivation == NoMidStepActivationAt(state)
UnanimousVerificationRequired == UnanimousVerificationRequiredAt(state)
NoTornFlagAcrossRanks == NoTornFlagAcrossRanksAt(state)
NoUnmapWhileReadingOrInflight == NoUnmapWhileReadingOrInflightAt(state)
NoStepAfterPoison == NoStepAfterPoisonAt(state)

Projection(st) ==
    <<st.phase[0], st.phase[1],
      st.readyFlag[0], st.readyFlag[1],
      st.coord, st.pending,
      IF st.unmapped THEN 1 ELSE 0,
      IF st.midStepFlip THEN 1 ELSE 0>>

ObservedState(v) ==
    [phase |-> [r \in Ranks |-> IF r = 0 THEN v[1] ELSE v[2]],
     readyFlag |-> [r \in Ranks |-> IF r = 0 THEN v[3] ELSE v[4]],
     coord |-> v[5],
     pending |-> v[6],
     unmapped |-> v[7] = 1,
     midStepFlip |-> v[8] = 1]

AllowedEdge(edge) ==
    LET before == ObservedState(edge[1])
        action == edge[2]
        after == ObservedState(edge[3])
    IN /\ Projection(before) = edge[1]
       /\ Projection(after) = edge[3]
       /\ ObservedSafe(before)
       /\ ObservedSafe(after)
       /\ CASE action[1] = 1 -> action[2] \in Ranks /\ BeginRead(before, after, action[2])
            [] action[1] = 2 -> action[2] \in Ranks /\ BeginVerify(before, after, action[2])
            [] action[1] = 3 -> action[2] \in Ranks /\ MarkVerified(before, after, action[2])
            [] action[1] = 4 -> action[2] \in Ranks /\ MarkFailedClosed(before, after, action[2])
            [] action[1] = 5 -> SubmitStep(before, after)
            [] action[1] = 6 -> CompleteStep(before, after)
            [] action[1] = 7 -> RequestQuiesce(before, after)
            [] action[1] = 8 -> BeginActivate(before, after)
            [] action[1] = 9 -> action[2] \in Ranks /\ PublishReadyFlag(before, after, action[2])
            [] action[1] = 10 -> FinishActivate(before, after)
            [] action[1] = 11 -> Unmap(before, after)
            [] action[1] = 12 -> RollbackAbort(before, after)
            [] action[1] = 13 -> PoisonRollback(before, after)
            [] OTHER -> FALSE

Spec == Init /\ [][Next]_state
=============================================================================
