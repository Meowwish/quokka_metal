if(AMReX_SPACEDIM EQUAL 3)
    quokka_add_problem(JOB_NAME SSPAGBDeposition ADD_TEST OFF)
    add_test(NAME SSPAGBDeposition_kernel COMMAND SSPAGBDeposition test.kernel_only=1 ${QuokkaTestParams})
    set(group_input ${QuokkaCode_SOURCE_DIR}/inputs/SSPAGBDeposition.toml)
    set(single_input ${QuokkaCode_SOURCE_DIR}/inputs/SSPAGBReturn.toml)
    add_test(NAME SSPAGBDeposition COMMAND SSPAGBDeposition ${single_input} ${QuokkaTestParams})
    add_test(NAME SSPAGBDeposition_groups COMMAND SSPAGBDeposition ${group_input} ${QuokkaTestParams})
    set_tests_properties(SSPAGBDeposition PROPERTIES FIXTURES_SETUP agb_deposit_checkpoint)
    add_test(NAME SSPAGBDeposition_restart COMMAND SSPAGBDeposition ${single_input} test.restart=1 ${QuokkaTestParams})
    set_tests_properties(SSPAGBDeposition_restart PROPERTIES FIXTURES_REQUIRED agb_deposit_checkpoint)
    if(AMReX_MPI AND MPIEXEC_EXECUTABLE)
        add_test(NAME SSPAGBDeposition_restart_mpi
            COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 2 ${MPIEXEC_PREFLAGS}
                $<TARGET_FILE:SSPAGBDeposition> ${MPIEXEC_POSTFLAGS} ${single_input} test.restart=1 ${QuokkaTestParams})
        set_tests_properties(SSPAGBDeposition_restart_mpi PROPERTIES FIXTURES_REQUIRED agb_deposit_checkpoint PROCESSORS 2)
    endif()

    # Keep the nonperiodic checkpoint separate from the periodic fixture.
    set(edge_dir ${CMAKE_CURRENT_BINARY_DIR}/open_z)
    file(MAKE_DIRECTORY ${edge_dir})
    add_test(NAME SSPAGBDeposition_open_z COMMAND SSPAGBDeposition ${single_input} test.open_z=1 ${QuokkaTestParams} WORKING_DIRECTORY ${edge_dir})
    set_tests_properties(SSPAGBDeposition_open_z PROPERTIES FIXTURES_SETUP agb_open_z_checkpoint)
    add_test(NAME SSPAGBDeposition_open_z_restart COMMAND SSPAGBDeposition ${single_input} test.open_z=1 test.restart=1 ${QuokkaTestParams}
        WORKING_DIRECTORY ${edge_dir})
    set_tests_properties(SSPAGBDeposition_open_z_restart PROPERTIES FIXTURES_REQUIRED agb_open_z_checkpoint)
    if(AMReX_MPI AND MPIEXEC_EXECUTABLE)
        add_test(NAME SSPAGBDeposition_open_z_restart_mpi
            COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 2 ${MPIEXEC_PREFLAGS}
                $<TARGET_FILE:SSPAGBDeposition> ${MPIEXEC_POSTFLAGS} ${single_input} test.open_z=1 test.restart=1 ${QuokkaTestParams}
            WORKING_DIRECTORY ${edge_dir})
        set_tests_properties(SSPAGBDeposition_open_z_restart_mpi PROPERTIES FIXTURES_REQUIRED agb_open_z_checkpoint PROCESSORS 2)
    endif()

    add_test(NAME SSPAGBDeposition_schedule COMMAND SSPAGBDeposition ${single_input} test.open_z=1 test.restart=1 test.schedule=1 ${QuokkaTestParams}
        WORKING_DIRECTORY ${edge_dir})
    set_tests_properties(SSPAGBDeposition_schedule PROPERTIES FIXTURES_REQUIRED agb_open_z_checkpoint)
    if(AMReX_MPI AND MPIEXEC_EXECUTABLE)
        add_test(NAME SSPAGBDeposition_schedule_mpi
            COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 2 ${MPIEXEC_PREFLAGS}
                $<TARGET_FILE:SSPAGBDeposition> ${MPIEXEC_POSTFLAGS} ${single_input} test.open_z=1 test.restart=1 test.schedule=1 ${QuokkaTestParams}
            WORKING_DIRECTORY ${edge_dir})
        set_tests_properties(SSPAGBDeposition_schedule_mpi PROPERTIES FIXTURES_REQUIRED agb_open_z_checkpoint PROCESSORS 2)
    endif()
endif()
