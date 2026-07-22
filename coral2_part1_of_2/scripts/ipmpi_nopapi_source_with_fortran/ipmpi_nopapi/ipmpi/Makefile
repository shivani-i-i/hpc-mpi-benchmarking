CC      = mpicxx
COPT    =  -shared -fPIC
# -g for debugging and -rdynamic for keeping the symbols
# COPT    = -g -O3 -shared -fPIC
# CFLAGS  = -Wall -fPIC -rdynamic -no-pie -std=c++11
# PAPI_DIR removed: PAPI unavailable on Colab, wall-clock timing used instead.
CFLAGS  =  -fPIC -std=c++11 -I. -fpermissive
LD      = $(CC)
LDFLAGS = $(COPT) -lpthread

PROFILER=ipmpi
SRC_DIR=src

MPI_DIR = $(PWD)/lib/

all: lib$(PROFILER).so

lib$(PROFILER).so: $(PROFILER).o helper.o fortran_bindings.o
		$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS)

$(PROFILER).o: $(SRC_DIR)/$(PROFILER).cpp
		$(CC) $(CFLAGS) -c $< -o $@ $(LDFLAGS)

helper.o: $(SRC_DIR)/helper.cpp
		$(CC) $(CFLAGS) -c $< -o $@ $(LDFLAGS)

fortran_bindings.o: $(SRC_DIR)/fortran_bindings.cpp
		$(CC) $(CFLAGS) -c $< -o $@ $(LDFLAGS)

install: lib$(PROFILER).so
		cp lib$(PROFILER).so $(MPI_DIR)

.PHONY: all clean install

clean:
		rm -rf *.o *.a
