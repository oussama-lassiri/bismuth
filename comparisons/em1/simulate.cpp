#include "schedule.hpp"
#include <cassert>
#include <cstdio>
#include <vector>
int simulate(BasisSlots plan,int batches) {
    std::vector<int> device(plan.slots,-1);
    int copies=0;
    for (int b=0;b<batches;b++) {
        std::vector<bool> used(plan.count,false);
        if(plan.source_copy(b)) { device[0]=plan.source; ++copies; }
        assert(device[0]==plan.source);
        for(int i=0;i<plan.count;i++) {
            int t=plan.sink(i,b), slot=plan.position(t);
            assert(t>=0 && t<plan.count && !used[t] && slot>=0 && slot<plan.slots);
            used[t]=true;
            if(plan.sink_copy(i,b)) { device[slot]=t; ++copies; }
            assert(device[slot]==t);
        }
    }
    return copies;
}
int main() {
    int cases=0;
    for(int count=1;count<=64;count++) for(int source=0;source<count;source++)
        for(int slots=1;slots<=count;slots++) {
            int target=count+4*(count-slots+(slots==1 && count>1));
            assert(simulate({count,source,slots},5)==target);
            ++cases;
        }
    std::printf("validated=%d\n",cases);
    for(int slots:{1,4,8,16,24,48}) {
        int c=simulate({48,16,slots},50);
        std::printf("slots=%d copies=%d bytes=%lld\n",slots,c,c*132710400LL);
    }
}
