import csv, sys
rows = list(csv.DictReader(open(sys.argv[1])))
nch = float(sys.argv[2]) if len(sys.argv) > 2 else 4
for r in rows[:int(sys.argv[3]) if len(sys.argv) > 3 else 50]:
    print("%6.2f%% %8.3f ms/chunk n/chunk=%6d avg=%8.1fus  %s" % (float(r["Time (%)"]), float(r["Total Time (ns)"]) / nch / 1e6,
          int(r["Instances"]) / nch, float(r["Avg (ns)"]) / 1e3, r["Name"][:120]))
