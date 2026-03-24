// SPDX-License-Identifier: MIT
pragma solidity ^0.8.19;

/**
 * @title CryptoPortfolioLogger
 * @dev Смарт-контракт для фіксації стану криптовалютного портфеля в блокчейні.
 * Забезпечує прозорість, незмінність та верифікацію записів.
 */
contract CryptoPortfolioLogger {

    struct PortfolioEntry {
        uint256 timestamp;
        string assetsJson;       // JSON з вагами активів
        uint256 totalValueUsd;   // Вартість у центах USD
        uint256 sharpeRatio;     // Коефіцієнт Шарпа * 10000
        string strategy;         // Назва стратегії
        address owner;
    }

    PortfolioEntry[] public portfolioHistory;
    mapping(address => uint256) public userEntryCount;
    address public contractOwner;

    event PortfolioLogged(
        address indexed owner,
        uint256 indexed entryId,
        uint256 timestamp,
        uint256 totalValueUsd,
        string strategy
    );

    constructor() {
        contractOwner = msg.sender;
    }

    /**
     * @dev Записати стан портфеля
     */
    function logPortfolio(
        string memory _assetsJson,
        uint256 _totalValueUsd,
        uint256 _sharpeRatio,
        string memory _strategy
    ) public returns (uint256) {
        uint256 entryId = portfolioHistory.length;

        portfolioHistory.push(PortfolioEntry({
            timestamp: block.timestamp,
            assetsJson: _assetsJson,
            totalValueUsd: _totalValueUsd,
            sharpeRatio: _sharpeRatio,
            strategy: _strategy,
            owner: msg.sender
        }));

        userEntryCount[msg.sender]++;
        emit PortfolioLogged(msg.sender, entryId, block.timestamp, _totalValueUsd, _strategy);
        return entryId;
    }

    /**
     * @dev Отримати запис за індексом
     */
    function getEntry(uint256 _index) public view returns (
        uint256, string memory, uint256, uint256, string memory, address
    ) {
        require(_index < portfolioHistory.length, "Entry does not exist");
        PortfolioEntry storage e = portfolioHistory[_index];
        return (e.timestamp, e.assetsJson, e.totalValueUsd, e.sharpeRatio, e.strategy, e.owner);
    }

    function getTotalEntries() public view returns (uint256) {
        return portfolioHistory.length;
    }
}
