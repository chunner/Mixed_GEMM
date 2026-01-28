# #!/bin/bash
# mkdir -p /mnt/huge
# # 原来的：
# # (mount | grep /mnt/huge) > /dev/null || mount -t hugetlbfs hugetlbfs /mnt/huge

# # 修改后的（显式指定 pagesize=2M）：
# (mount | grep /mnt/huge) > /dev/null || mount -t hugetlbfs -o pagesize=2M hugetlbfs /mnt/huge
# for i in /sys/devices/system/node/node[0-9]*
# do
# 	echo 512 > "$i"/hugepages/hugepages-2048kB/nr_hugepages
# done
# #!/bin/bash

# 创建挂载点（为了区分，建议改名，例如 /mnt/huge_1g）
mkdir -p /mnt/huge_1g

# 1. 挂载 Hugetlbfs
# 显式指定 pagesize=1G
(mount | grep /mnt/huge_1g) > /dev/null || mount -t hugetlbfs -o pagesize=1G hugetlbfs /mnt/huge_1g

# 2. 分配大页数量
# 遍历每个 NUMA 节点
for i in /sys/devices/system/node/node[0-9]*
do
    # 注意：路径变成了 hugepages-1048576kB (即 1GB)
    # 这里的 '4' 是你想要分配的页数，请根据内存总大小调整
    # 4 * 1GB = 4GB 内存
    echo 4 > "$i"/hugepages/hugepages-1048576kB/nr_hugepages
done