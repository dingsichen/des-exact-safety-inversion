"""Release planning and event replay for ordered jobs.

For job i, B_i is the sum of the preceding service times. Subtracting B
from both processing-time arrays lets the inverse use zero service time
in the shifted coordinates.
"""
import heapq
import numpy as np
from vendor_inverse import last_unsafe_margin,tolerance_index

def workload(tau):
    return np.concatenate((np.zeros((tau.shape[0],1)),np.cumsum(tau[:,:-1],axis=1)),axis=1)

def starts(prediction,margin,tau,delta):
    b=workload(tau);out=np.zeros_like(prediction)
    for i in range(1,prediction.shape[1]):
        rhs=out[:,:i]+prediction[:,:i]-prediction[:,i,None]+b[:,i,None]-b[:,:i]+margin-delta
        out[:,i]=np.maximum(0,np.max(rhs,axis=1))
    return out

def execute(duration,launch,tau):
    b=workload(tau);r=duration+launch
    pick=np.maximum.accumulate(r-b,axis=1)+b
    dwell=pick-r
    return pick[:,-1]+tau[:,-1],dwell,r,pick

def scores(prediction,duration,tau,delta):
    b=workload(tau);error=duration-prediction
    exact=last_unsafe_margin(prediction-b,duration-b,tau=0.,delta=delta)
    prefix=np.maximum.accumulate(error,axis=1)
    directed=np.maximum(0,np.max(prefix[:,:-1]-error[:,1:],axis=1))
    symmetric=np.ptp(error,axis=1)
    assert np.all(exact<=directed+1e-7) and np.all(directed<=symmetric+1e-7)
    return dict(exact=exact,directed_range=directed,symmetric_range=symmetric)

def replay(duration,launch,tau):
    """Independent event heap with starts, autonomous completions and finishes."""
    n=len(duration);events=[(float(t),'start',i) for i,t in enumerate(launch)]
    heapq.heapify(events);state=['loaded']*n;completion=np.zeros(n);pick=np.zeros(n)
    next_item=0;busy=False;end=0.
    while events:
        now=events[0][0];batch=[]
        while events and abs(events[0][0]-now)<1e-10:batch.append(heapq.heappop(events))
        for _,event,i in batch:
            if event=='start':
                assert state[i]=='loaded';state[i]='processing'
                heapq.heappush(events,(now+float(duration[i]),'complete',i))
            elif event=='complete':
                assert state[i]=='processing';state[i]='ready';completion[i]=now
            else:
                assert state[i]=='serving';state[i]='finished';busy=False;end=now
        if not busy and next_item<n and state[next_item]=='ready':
            i=next_item;pick[i]=now;state[i]='serving';busy=True;next_item+=1
            heapq.heappush(events,(now+float(tau[i]),'finish',i))
    assert state==['finished']*n
    return end,pick-completion,pick

def validate():
    rng=np.random.default_rng(481927);checks=0;max_error=0
    for n in (3,6,12,32):
        mu=rng.uniform(10,60,(40,n));truth=rng.uniform(5,70,(40,n));tau=rng.uniform(1,20,(40,n));delta=2.
        ss=scores(mu,truth,tau,delta)['exact']
        for row in range(40):
            for u in (ss[row],ss[row]+.01,ss[row]+10):
                launch=starts(mu[row:row+1],u,tau[row:row+1],delta)
                cycle,dwell,_,pick=execute(truth[row:row+1],launch,tau[row:row+1])
                rc,rd,rp=replay(truth[row],launch[0],tau[row])
                e=max(abs(rc-cycle[0]),np.max(abs(rd-dwell[0])),np.max(abs(rp-pick[0])))
                max_error=max(max_error,float(e));assert e<1e-8
                assert np.max(dwell)<=delta+1e-7
                checks+=1
            if ss[row]>1e-5:
                launch=starts(mu[row:row+1],ss[row]-1e-5,tau[row:row+1],delta)
                assert execute(truth[row:row+1],launch,tau[row:row+1])[1].max()>delta
                checks+=1
    return dict(passed=True,heterogeneous_event_and_tail_checks=checks,max_error=max_error)
