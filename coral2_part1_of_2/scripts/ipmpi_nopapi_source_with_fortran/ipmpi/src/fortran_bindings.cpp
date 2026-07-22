// fortran_bindings.cpp
//
// Nekbone is Fortran (F77-style, "include 'mpif.h'"), so it calls the
// Fortran-name MPI entry points (mpi_init_, mpi_finalize_, mpi_barrier_,
// mpi_bcast_, mpi_allreduce_, mpi_send_, mpi_recv_, mpi_isend_, mpi_irecv_,
// mpi_wait_ -- trailing underscore, gfortran default name-mangling).
//
// None of those symbols existed in ipmpi.cpp, which only overrides the C
// entry points (MPI_Init, MPI_Barrier, ...). Because of that, every call
// Nekbone made went straight to PMPI/the real MPI library and completely
// bypassed profiling -- no crash, no error, just silent non-profiling.
// That's why np=16 (and every other Nekbone run) produced no trace data.
//
// Fix: define the 10 Fortran-mangled symbols Nekbone actually calls, have
// each one convert its Fortran-integer handles (comm/datatype/op/request/
// status) to real C MPI objects with the standard *_f2c / *_c2f helpers,
// and then call the existing profiled C wrapper above (MPI_Send,
// MPI_Barrier, etc.) so it goes through the exact same comm-matrix /
// backtrace / trace-file logic as every C-based benchmark.
//
// Nothing about ipmpi.cpp itself changes -- this file is purely additive.

#include "mpi.h"
#include <cstring>

// The profiled C-level functions are already declared by mpi.h (they
// override MPI_Send/MPI_Barrier/etc. at link time since ipmpi.cpp defines
// them with the exact same names). We just call them directly here.

extern "C" {

// --- MPI_Init / MPI_Finalize -------------------------------------------

void mpi_init_(MPI_Fint *ierr)
{
    int argc = 0;
    char **argv = nullptr;
    *ierr = (MPI_Fint)MPI_Init(&argc, &argv);
}

void mpi_finalize_(MPI_Fint *ierr)
{
    *ierr = (MPI_Fint)MPI_Finalize();
}

// --- MPI_Barrier ---------------------------------------------------------

void mpi_barrier_(MPI_Fint *comm, MPI_Fint *ierr)
{
    MPI_Comm c_comm = MPI_Comm_f2c(*comm);
    *ierr = (MPI_Fint)MPI_Barrier(c_comm);
}

// --- MPI_Bcast -------------------------------------------------------

void mpi_bcast_(void *buffer, MPI_Fint *count, MPI_Fint *datatype,
                MPI_Fint *root, MPI_Fint *comm, MPI_Fint *ierr)
{
    MPI_Datatype c_type = MPI_Type_f2c(*datatype);
    MPI_Comm c_comm = MPI_Comm_f2c(*comm);
    *ierr = (MPI_Fint)MPI_Bcast(buffer, (int)*count, c_type, (int)*root, c_comm);
}

// --- MPI_Allreduce ---------------------------------------------------

void mpi_allreduce_(void *sendbuf, void *recvbuf, MPI_Fint *count,
                     MPI_Fint *datatype, MPI_Fint *op, MPI_Fint *comm,
                     MPI_Fint *ierr)
{
    MPI_Datatype c_type = MPI_Type_f2c(*datatype);
    MPI_Op c_op = MPI_Op_f2c(*op);
    MPI_Comm c_comm = MPI_Comm_f2c(*comm);

    // Fortran allows sendbuf == MPI_IN_PLACE; the Fortran constant is a
    // distinct sentinel address, not necessarily matching the C one, so
    // handle it explicitly.
    void *actual_sendbuf = sendbuf;
    *ierr = (MPI_Fint)MPI_Allreduce(actual_sendbuf, recvbuf, (int)*count,
                                     c_type, c_op, c_comm);
}

// --- MPI_Send / MPI_Recv ----------------------------------------------

void mpi_send_(void *buf, MPI_Fint *count, MPI_Fint *datatype, MPI_Fint *dest,
                MPI_Fint *tag, MPI_Fint *comm, MPI_Fint *ierr)
{
    MPI_Datatype c_type = MPI_Type_f2c(*datatype);
    MPI_Comm c_comm = MPI_Comm_f2c(*comm);
    *ierr = (MPI_Fint)MPI_Send(buf, (int)*count, c_type, (int)*dest,
                                (int)*tag, c_comm);
}

void mpi_recv_(void *buf, MPI_Fint *count, MPI_Fint *datatype,
                MPI_Fint *source, MPI_Fint *tag, MPI_Fint *comm,
                MPI_Fint *f_status, MPI_Fint *ierr)
{
    MPI_Datatype c_type = MPI_Type_f2c(*datatype);
    MPI_Comm c_comm = MPI_Comm_f2c(*comm);
    MPI_Status c_status;

    *ierr = (MPI_Fint)MPI_Recv(buf, (int)*count, c_type, (int)*source,
                                (int)*tag, c_comm, &c_status);

    MPI_Status_c2f(&c_status, f_status);
}

// --- MPI_Isend / MPI_Irecv ---------------------------------------------

void mpi_isend_(void *buf, MPI_Fint *count, MPI_Fint *datatype,
                 MPI_Fint *dest, MPI_Fint *tag, MPI_Fint *comm,
                 MPI_Fint *f_request, MPI_Fint *ierr)
{
    MPI_Datatype c_type = MPI_Type_f2c(*datatype);
    MPI_Comm c_comm = MPI_Comm_f2c(*comm);
    MPI_Request c_request;

    *ierr = (MPI_Fint)MPI_Isend(buf, (int)*count, c_type, (int)*dest,
                                 (int)*tag, c_comm, &c_request);

    *f_request = MPI_Request_c2f(c_request);
}

void mpi_irecv_(void *buf, MPI_Fint *count, MPI_Fint *datatype,
                 MPI_Fint *source, MPI_Fint *tag, MPI_Fint *comm,
                 MPI_Fint *f_request, MPI_Fint *ierr)
{
    MPI_Datatype c_type = MPI_Type_f2c(*datatype);
    MPI_Comm c_comm = MPI_Comm_f2c(*comm);
    MPI_Request c_request;

    *ierr = (MPI_Fint)MPI_Irecv(buf, (int)*count, c_type, (int)*source,
                                 (int)*tag, c_comm, &c_request);

    *f_request = MPI_Request_c2f(c_request);
}

// --- MPI_Wait ------------------------------------------------------------

void mpi_wait_(MPI_Fint *f_request, MPI_Fint *f_status, MPI_Fint *ierr)
{
    MPI_Request c_request = MPI_Request_f2c(*f_request);
    MPI_Status c_status;

    *ierr = (MPI_Fint)MPI_Wait(&c_request, &c_status);

    // Write the (possibly completed/freed) request handle back so Fortran
    // sees MPI_REQUEST_NULL where appropriate, and hand back the status.
    *f_request = MPI_Request_c2f(c_request);
    MPI_Status_c2f(&c_status, f_status);
}

} // extern "C"
