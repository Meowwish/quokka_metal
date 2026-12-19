if(AMReX_SPACEDIM EQUAL 3)
    quokka_add_problem(JOB_NAME SSPAGBDeposition ADD_TEST OFF)
    add_test(NAME SSPAGBDeposition_kernel COMMAND SSPAGBDeposition ${QuokkaTestParams})
endif()
