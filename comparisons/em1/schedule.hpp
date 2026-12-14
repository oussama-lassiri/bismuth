// Device-independent index logic for a comparison build only.
struct BasisSlots {
    int count, source, slots;
    // Keep leading slices (including the source) and use one replaceable slot.
    // Reverse the scan on odd batches so its first unpinned slice is resident.
    int fixed() const { return slots == count ? count : slots - 1; }
    int sink(int i, int batch) const {
        int u = (slots > 1 && (batch & 1) && i >= fixed()) ? count-1-(i-fixed()) : i;
        return (u+source)%count;
    }
    int position(int t) const {
        int u=(t-source+count)%count;
        return u<fixed() ? u : slots-1;
    }
    bool source_copy(int batch) const { return batch == 0 || (slots == 1 && count > 1); }
    bool sink_copy(int i,int batch) const {
        if (i==0) return false;
        return batch==0 || slots==1 || i>fixed();
    }
};
