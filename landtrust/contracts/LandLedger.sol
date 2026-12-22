// SPDX-License-Identifier: MIT
pragma solidity ^0.8.20;

/// @title LandLedger — multi-authority, AI-gated land-registration contract (reference)
/// @notice Reference implementation of the on-chain admission rules evaluated in the
///         paper. Personal data never touches the chain: parties are salted SHA-256
///         commitments. Every record carries the AI risk tier, score, model-version
///         hash and explanation hash so that automated decisions are auditable.
/// @dev    Not audited. Not compiled in the authors' artefact-generation environment;
///         the Python ledger in `landtrust/ledger.py` is the implementation that was
///         benchmarked. Use a recent solc (>=0.8.20) and add tests before any use.
contract LandLedger {
    enum Tier { Clear, Review, Block }

    struct Proposal {
        uint256 parcel;
        bytes32 seller;        // commitment of current owner
        bytes32 buyer;         // commitment of new owner
        bytes32 deedHash;      // hash of the registered deed document (off-chain)
        Tier tier;             // AI triage tier
        uint32 scoreE6;        // calibrated fraud probability x 1e6
        bytes32 modelHash;     // hash of the model artefact that produced the score
        bytes32 explHash;      // hash of the Shapley explanation record
        bool humanOverride;    // set by the Registrar for Block-tier proposals
        uint8 endorsements;
        bool executed;
    }

    address public immutable registrar;
    uint8 public immutable threshold;              // k of n
    mapping(address => bool) public isAuthority;
    uint8 public authorityCount;

    mapping(uint256 => bytes32) public ownerOf;    // parcel -> owner commitment
    mapping(bytes32 => Proposal) public proposals; // txId -> proposal
    mapping(bytes32 => mapping(address => bool)) public endorsed;

    event Proposed(bytes32 indexed txId, uint256 indexed parcel, Tier tier, uint32 scoreE6);
    event Endorsed(bytes32 indexed txId, address indexed authority, uint8 count);
    event Overridden(bytes32 indexed txId);
    event Registered(bytes32 indexed txId, uint256 indexed parcel, bytes32 buyer);

    error NotAuthority();
    error NotRegistrar();
    error Exists();
    error Unknown();
    error AlreadyEndorsed();
    error AlreadyExecuted();
    error SellerNotOwner();
    error InsufficientEndorsements();
    error BlockedByAI();

    modifier onlyAuthority() {
        if (!isAuthority[msg.sender]) revert NotAuthority();
        _;
    }

    constructor(address[] memory authorities, uint8 k) {
        require(k > 0 && k <= authorities.length, "bad threshold");
        registrar = msg.sender;
        threshold = k;
        for (uint256 i = 0; i < authorities.length; i++) {
            require(!isAuthority[authorities[i]], "duplicate");
            isAuthority[authorities[i]] = true;
        }
        authorityCount = uint8(authorities.length);
    }

    /// @notice Genesis registration of an existing title (registrar only, once per parcel).
    function genesis(uint256 parcel, bytes32 owner) external {
        if (msg.sender != registrar) revert NotRegistrar();
        require(ownerOf[parcel] == bytes32(0), "exists");
        ownerOf[parcel] = owner;
    }

    function propose(bytes32 txId, Proposal calldata p) external onlyAuthority {
        if (proposals[txId].deedHash != bytes32(0)) revert Exists();   // replay guard
        Proposal storage s = proposals[txId];
        s.parcel = p.parcel;
        s.seller = p.seller;
        s.buyer = p.buyer;
        s.deedHash = p.deedHash;
        s.tier = p.tier;
        s.scoreE6 = p.scoreE6;
        s.modelHash = p.modelHash;
        s.explHash = p.explHash;
        emit Proposed(txId, p.parcel, p.tier, p.scoreE6);
    }

    function endorse(bytes32 txId) external onlyAuthority {
        Proposal storage s = proposals[txId];
        if (s.deedHash == bytes32(0)) revert Unknown();
        if (s.executed) revert AlreadyExecuted();
        if (endorsed[txId][msg.sender]) revert AlreadyEndorsed();
        endorsed[txId][msg.sender] = true;
        s.endorsements += 1;
        emit Endorsed(txId, msg.sender, s.endorsements);
    }

    function overrideBlock(bytes32 txId) external {
        if (msg.sender != registrar) revert NotRegistrar();
        Proposal storage s = proposals[txId];
        if (s.deedHash == bytes32(0)) revert Unknown();
        s.humanOverride = true;
        emit Overridden(txId);
    }

    /// @notice Atomic mutation: ownership changes in the same step as registration,
    ///         so a parcel cannot be sold twice by its previous owner.
    function execute(bytes32 txId) external {
        Proposal storage s = proposals[txId];
        if (s.deedHash == bytes32(0)) revert Unknown();
        if (s.executed) revert AlreadyExecuted();
        if (s.endorsements < threshold) revert InsufficientEndorsements();
        if (s.tier == Tier.Block && !s.humanOverride) revert BlockedByAI();
        if (ownerOf[s.parcel] != s.seller) revert SellerNotOwner();
        s.executed = true;
        ownerOf[s.parcel] = s.buyer;
        emit Registered(txId, s.parcel, s.buyer);
    }
}
