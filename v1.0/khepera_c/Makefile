CC_HOST    := gcc
CFLAGS     := -O2 -std=c99 -Wall -Wextra
LDFLAGS    := -lm

# Khepera IV cross-compiler (Section 5.2 of Khepera IV User Manual)
KHEPERA_CC := /usr/local/khepera4-oetools/tmp/sysroots/i686-linux/usr/armv7a/bin/arm-angstrom-linux-gnueabi-gcc
KHEPERA_INC := /usr/local/khepera4-oetools/tmp/sysroots/i686-linux/usr/include
KHEPERA_LIB := /usr/local/khepera4-oetools/tmp/sysroots/armv7a-angstrom-linux-gnueabi/lib
KHEPERA_FLAGS := -O2 -std=c99 -march=armv7-a -mtune=cortex-a8 -DUSE_LIBKHEPERA -I$(KHEPERA_INC)
KHEPERA_LD := -L$(KHEPERA_LIB) -lkhepera -lm

.PHONY: all host khepera weights clean

all: host

weights:
	/home/andy/Desktop/NeuroMesh/.venv/bin/python export_c_weights.py

snn_weights.h: ../checkpoints/neuromesh_snn_ppo.pt
	/home/andy/Desktop/NeuroMesh/.venv/bin/python export_c_weights.py

host: snn_weights.h khepera_node libsnn_core.so

libsnn_core.so: snn_core.c snn_core.h snn_weights.h
	$(CC_HOST) $(CFLAGS) -shared -fPIC snn_core.c $(LDFLAGS) -o libsnn_core.so

khepera_node: khepera_node.c snn_core.c snn_core.h snn_weights.h
	$(CC_HOST) $(CFLAGS) khepera_node.c snn_core.c $(LDFLAGS) -o khepera_node

khepera: snn_weights.h khepera_node.c snn_core.c snn_core.h
	$(KHEPERA_CC) $(KHEPERA_FLAGS) khepera_node.c snn_core.c $(KHEPERA_LD) -o khepera_node_arm

clean:
	rm -f khepera_node khepera_node_arm libsnn_core.so
